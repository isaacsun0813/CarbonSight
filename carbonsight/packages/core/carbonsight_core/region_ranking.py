"""
Single orchestration path for ranking AWS regions by estimated carbon.

CLI and API use :class:`AwsRegionRankingService` so region loops, enabled-region,
quota, availability, and confidence rules stay in sync.
Sequential WattTime calls: the client token cache is not thread-safe for parallel forecasts.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite

from httpx import HTTPError

from carbonsight_core.cloud.aws.availability import InstanceAvailabilityChecker
from carbonsight_core.cloud.aws.enabled_regions import EnabledRegionsProvider
from carbonsight_core.cloud.aws.gpu_catalog import (
    aws_gpu_instance_spec,
    aws_job_estimate_unavailable,
    aws_job_quota_vcpus,
)
from carbonsight_core.cloud.aws.quota import QuotaChecker
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator
from carbonsight_core.estimator.pricing import CostEstimate, estimate_job_cost
from carbonsight_core.mapping.registry import (
    CloudRegionEntry,
    Registry,
    is_plannable_aws_region,
    mapping_confidence,
)
from carbonsight_core.models import EstimateResult, JobSpec
from carbonsight_core.watttime import WattTimeClient, WattTimeError

IMMEDIATE_BASELINE_POLICY = "immediate_ondemand_v1"
_ENABLED_REGION_SKIP_REASON = "region not enabled for this AWS account"


@dataclass(frozen=True, slots=True)
class ImmediateBaseline:
    decision_utc: datetime
    policy: str = IMMEDIATE_BASELINE_POLICY
    mode: str = "on_demand"
    region: str | None = None
    instance_type: str | None = None
    hourly_usd: float | None = None
    price_source: str | None = None
    forecast_end_utc: datetime | None = None
    cost_usd: float | None = None
    forecast_source: str | None = None
    co2_kg: float | None = None
    forecast: str | None = None
    detail: str = ""


class AwsRegionRankingService:
    """Load registry + WattTime once; enumerate AWS regions and build :class:`EstimateResult` rows."""

    __slots__ = (
        "_registry",
        "_quota_checker",
        "_availability_checker",
        "_enabled_regions_provider",
        "_estimator",
    )

    def __init__(
        self,
        registry: Registry,
        watt_time: WattTimeClient,
        *,
        quota_checker: QuotaChecker | None = None,
        availability_checker: InstanceAvailabilityChecker | None = None,
        enabled_regions_provider: EnabledRegionsProvider | None = None,
    ) -> None:
        self._registry = registry
        self._quota_checker = quota_checker
        self._availability_checker = availability_checker
        self._enabled_regions_provider = enabled_regions_provider
        self._estimator = JobCarbonEstimator(watt_time)

    def collect_estimates(
        self,
        job: JobSpec,
        *,
        use_spot: bool = False,
        region_pin: str | None = None,
        on_region_skip: Callable[[str, str], None] | None = None,
        on_estimate_error: Callable[[str, BaseException], None] | None = None,
    ) -> list[EstimateResult]:
        """
        One pass over registry: optional enabled-region, quota, availability filters, then estimate.

        Callbacks are optional I/O hooks (e.g. typer.echo); core stays free of CLI dependencies.
        """
        estimates: list[EstimateResult] = []
        energy_samples_mwh: list[float] | None = None
        for entry in self._candidates(job, use_spot, region_pin, on_region_skip, require_mapping=True):
            conf = mapping_confidence(
                entry.s_source, entry.s_geo, entry.s_wt_stability, entry.s_recency
            )
            try:
                if energy_samples_mwh is None:
                    energy_samples_mwh = self._estimator.sample_energy_mwh(job)
                estimates.append(
                    self._estimator.estimate_region(
                        job,
                        entry.provider,
                        entry.region_code,
                        entry.wt_regions,
                        conf,
                        use_spot=use_spot,
                        energy_samples_mwh=energy_samples_mwh,
                    )
                )
            except Exception as err:
                if on_estimate_error is not None:
                    on_estimate_error(entry.region_code, err)
        return estimates

    def immediate_on_demand_baseline(
        self,
        job: JobSpec,
        decision_utc: datetime,
        *,
        region_pin: str | None = None,
    ) -> ImmediateBaseline:
        start = decision_utc.astimezone(UTC)
        unavailable = aws_job_estimate_unavailable(job)
        if unavailable:
            return ImmediateBaseline(start, detail=unavailable)
        spec = aws_gpu_instance_spec(job.gpu_type)
        assert spec is not None

        offers: list[tuple[CloudRegionEntry, CostEstimate]] = []
        for entry in self._candidates(job, False, region_pin):
            price = estimate_job_cost(job.gpu_type, job.gpu_count, 1.0, entry.region_code, use_spot=False)
            if isfinite(price.usd) and price.usd >= 0:
                offers.append((entry, price))
        if not offers:
            return ImmediateBaseline(start, detail="no eligible priced on-demand region")
        entry, price = min(offers, key=lambda offer: (offer[1].usd, offer[0].region_code))

        end = start + timedelta(hours=job.duration_hours if job.has_duration_estimate else 1)
        carbon = None
        forecast = None
        detail = "" if job.has_duration_estimate else "useful runtime unavailable at decision"
        try:
            if not entry.wt_regions:
                raise ValueError("missing baseline mapping")
            forecast = self._estimator.capture_forecast(entry.wt_regions, start, end)
            if job.has_duration_estimate:
                carbon = self._estimator.forecast_window_carbon(job, forecast, start, end)
        except (HTTPError, WattTimeError, ValueError, KeyError, TypeError, OverflowError):
            detail = "baseline forecast unavailable or incomplete"
        return ImmediateBaseline(
            start, region=entry.region_code, instance_type=spec.instance_type, hourly_usd=price.usd,
            price_source=price.notes[0] if price.notes else "cost:static_ondemand",
            forecast_end_utc=end, co2_kg=carbon, forecast=forecast, detail=detail,
            cost_usd=price.usd * job.duration_hours if job.has_duration_estimate else None,
            forecast_source="WattTime" if forecast is not None else None,
        )

    def _candidates(
        self,
        job: JobSpec,
        use_spot: bool,
        region_pin: str | None,
        on_region_skip: Callable[[str, str], None] | None = None,
        *,
        require_mapping: bool = False,
    ) -> Iterator[CloudRegionEntry]:
        enabled_regions = (
            self._enabled_regions_provider.enabled_region_codes()
            if self._enabled_regions_provider is not None else None
        )
        pinned_codes = frozenset({region_pin}) if region_pin else None
        quota_vcpus = aws_job_quota_vcpus(job)
        for entry in self._registry.all_regions():
            if not is_plannable_aws_region(entry, pinned_codes, require_mapping=require_mapping):
                continue
            reason = self._region_skip_reason(entry, job, use_spot, enabled_regions, quota_vcpus)
            if reason is None:
                yield entry
            elif on_region_skip is not None:
                on_region_skip(entry.region_code, reason)

    def _region_skip_reason(
        self,
        entry: CloudRegionEntry,
        job: JobSpec,
        use_spot: bool,
        enabled_regions: frozenset[str] | None,
        quota_vcpus: int | None,
    ) -> str | None:
        if enabled_regions is not None and entry.region_code not in enabled_regions:
            return _ENABLED_REGION_SKIP_REASON
        if self._quota_checker is not None and quota_vcpus is not None:
            quota = self._quota_checker.check_gpu_quota(
                entry.region_code, quota_vcpus,
                gpu_type=job.gpu_type, use_spot=use_spot,
            )
            if not quota.allowed:
                return quota.reason
        if self._availability_checker is not None and job.gpu_count:
            offering = self._availability_checker.check_instance_offering(entry.region_code, job.gpu_type)
            if not offering.available:
                return offering.reason
        return None

    @staticmethod
    def rank_greenest_first_then_cost_ceiling(
        estimates: list[EstimateResult],
        max_cost_premium: float,
    ) -> tuple[list[EstimateResult], float, float]:
        """
        Sort by lowest mean CO₂; keep regions with cost <= (1 + premium) * cheapest.

        If none qualify, return the single greenest row so output is never empty when `estimates` is non-empty.

        Returns ``(visible_rows, min_cost_usd, cost_ceiling_usd)``.
        """
        if not estimates:
            return [], 0.0, 0.0
        sorted_by_co2 = sorted(estimates, key=lambda r: r.expected_co2_kg_mean)
        min_cost = min(r.expected_cost_usd for r in sorted_by_co2)
        cost_ceiling = min_cost * (1 + max_cost_premium)
        affordable = [r for r in sorted_by_co2 if r.expected_cost_usd <= cost_ceiling]
        visible = affordable if affordable else sorted_by_co2[:1]
        return visible, min_cost, cost_ceiling

    @staticmethod
    def pick_best_region_for_launch(
        estimates: list[EstimateResult],
        max_cost_premium: float,
    ) -> EstimateResult | None:
        """Greenest region within cost premium; None if ``estimates`` is empty."""
        visible, _, _ = AwsRegionRankingService.rank_greenest_first_then_cost_ceiling(
            estimates, max_cost_premium
        )
        return visible[0] if visible else None


def collect_aws_region_estimates(
    job: JobSpec,
    registry: Registry,
    watt_time: WattTimeClient,
    *,
    use_spot: bool = False,
    quota_checker: QuotaChecker | None = None,
    availability_checker: InstanceAvailabilityChecker | None = None,
    enabled_regions_provider: EnabledRegionsProvider | None = None,
    on_region_skip: Callable[[str, str], None] | None = None,
    on_estimate_error: Callable[[str, BaseException], None] | None = None,
) -> list[EstimateResult]:
    """Backward-compatible wrapper around :meth:`AwsRegionRankingService.collect_estimates`."""
    return AwsRegionRankingService(
        registry,
        watt_time,
        quota_checker=quota_checker,
        availability_checker=availability_checker,
        enabled_regions_provider=enabled_regions_provider,
    ).collect_estimates(
        job,
        use_spot=use_spot,
        on_region_skip=on_region_skip,
        on_estimate_error=on_estimate_error,
    )


def rank_greenest_first_then_cost_ceiling(
    estimates: list[EstimateResult],
    max_cost_premium: float,
) -> tuple[list[EstimateResult], float, float]:
    """Delegate to :meth:`AwsRegionRankingService.rank_greenest_first_then_cost_ceiling`."""
    return AwsRegionRankingService.rank_greenest_first_then_cost_ceiling(estimates, max_cost_premium)


def pick_best_region_for_launch(
    estimates: list[EstimateResult],
    max_cost_premium: float,
) -> EstimateResult | None:
    """Delegate to :meth:`AwsRegionRankingService.pick_best_region_for_launch`."""
    return AwsRegionRankingService.pick_best_region_for_launch(estimates, max_cost_premium)
