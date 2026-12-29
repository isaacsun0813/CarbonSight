"""
Single orchestration path for ranking AWS regions by estimated carbon.

CLI and API use :class:`AwsRegionRankingService` so region loops, enabled-region,
quota, availability, and confidence rules stay in sync.
Sequential WattTime calls: the client token cache is not thread-safe for parallel forecasts.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

from carbonsight_core.cloud.aws.availability import InstanceAvailabilityChecker
from carbonsight_core.cloud.aws.enabled_regions import EnabledRegionsProvider
from carbonsight_core.cloud.aws.gpu_catalog import (
    aws_instance_for_job,
    aws_job_estimate_unavailable,
    aws_job_quota_vcpus,
)
from carbonsight_core.cloud.aws.prices import PriceTable, packaged_prices
from carbonsight_core.cloud.aws.quota import QuotaChecker
from carbonsight_core.cloud.aws.transfer_prices import packaged_transfer_prices
from carbonsight_core.data_transfer import DataMove, JobTransfer
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator
from carbonsight_core.heuristics.base import RankingRequest, RegionPolicy
from carbonsight_core.heuristics.missing_data import MissingDataPolicy
from carbonsight_core.heuristics.normal_region import NormalRegionRule
from carbonsight_core.heuristics.spot_cost import SpotBelowOnDemandPolicy
from carbonsight_core.mapping.registry import (
    CloudRegionEntry,
    Registry,
    is_plannable_aws_region,
)
from carbonsight_core.models import (
    EstimateResult,
    ExcludedRegion,
    ForecastWindow,
    JobSpec,
    RegionRanking,
)
from carbonsight_core.watttime import MAX_FORECAST_HOURS, ForecastSource, WattTimeError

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


def _with_move(row: EstimateResult, move: DataMove | None) -> EstimateResult:
    """``row`` with the cost and carbon of moving the data there added."""
    if move is None:
        return row

    def add(value: float | None, extra: float | None) -> float | None:
        return value if value is None or extra is None else value + extra

    return row.model_copy(update={
        "expected_cost_usd": add(row.expected_cost_usd, move.cost_usd),
        "expected_co2_kg_mean": add(row.expected_co2_kg_mean, move.co2_kg),
        "expected_co2_kg_p10": add(row.expected_co2_kg_p10, move.co2_kg),
        "expected_co2_kg_p90": add(row.expected_co2_kg_p90, move.co2_kg),
        "transfer_cost_usd": move.cost_usd,
        "transfer_co2_kg": move.co2_kg,
        "transfer_hours": move.hours,
    })


class AwsRegionRankingService:
    """Load registry + WattTime once; enumerate AWS regions and build :class:`EstimateResult` rows."""

    __slots__ = (
        "_registry",
        "_quota_checker",
        "_availability_checker",
        "_enabled_regions_provider",
        "_estimator",
        "_policies",
        "_prices",
        "_forecast_hours",
    )

    def __init__(
        self,
        registry: Registry,
        watt_time: ForecastSource,
        *,
        quota_checker: QuotaChecker | None = None,
        availability_checker: InstanceAvailabilityChecker | None = None,
        enabled_regions_provider: EnabledRegionsProvider | None = None,
        policies: Sequence[RegionPolicy] = (MissingDataPolicy(), SpotBelowOnDemandPolicy()),
        prices: PriceTable | None = None,
        forecast_hours: int = MAX_FORECAST_HOURS,
    ) -> None:
        self._policies = policies
        self._prices = prices or packaged_prices()
        self._registry = registry
        self._quota_checker = quota_checker
        self._availability_checker = availability_checker
        self._enabled_regions_provider = enabled_regions_provider
        self._forecast_hours = forecast_hours
        self._estimator = JobCarbonEstimator(
            watt_time, prices=self._prices, forecast_hours=forecast_hours,
        )

    def rank(
        self, job: JobSpec, request: RankingRequest, *, use_spot: bool = False,
    ) -> RegionRanking:
        """Estimate every eligible region, apply the policies in order, then sort greenest first."""
        excluded: list[ExcludedRegion] = []
        start = datetime.now(UTC)
        rows = self.collect_estimates(
            job,
            use_spot=use_spot,
            region_pin=request.region_pin,
            regions=request.regions,
            start=start,
            on_region_skip=lambda region, reason: excluded.append(
                ExcludedRegion(region=region, rule="preflight", reason=reason)
            ),
        )
        request = replace(
            request, use_spot=use_spot,
            on_demand_usd=self._normal_on_demand_usd(job, request, start) if use_spot else None,
            unpriced_moves=frozenset(
                row.cloud_region for row in rows if not self._move_is_priced(job, row.cloud_region)
            ),
        )
        for policy in self._policies:
            rows, dropped = policy.apply(rows, request)
            excluded += dropped
        rows = sorted(rows, key=lambda row: row.expected_co2_kg_mean)
        window = ForecastWindow(
            start_utc=start,
            end_utc=start + timedelta(hours=job.duration_hours),
            extrapolated_hours=max(0.0, job.duration_hours - self._forecast_hours),
        )
        return RegionRanking(
            regions=rows,
            excluded=excluded,
            forecast_window=window,
            price_source=(
                None if aws_instance_for_job(job) is None
                else self._prices.label(use_spot=use_spot)
            ),
        )

    def collect_estimates(
        self,
        job: JobSpec,
        *,
        use_spot: bool = False,
        region_pin: str | None = None,
        regions: frozenset[str] | None = None,
        on_region_skip: Callable[[str, str], None] | None = None,
        start: datetime | None = None,
    ) -> list[EstimateResult]:
        """
        One pass over registry: optional enabled-region, quota, availability filters, then estimate.

        Callbacks are optional I/O hooks (e.g. typer.echo); core stays free of CLI dependencies.
        """
        estimates: list[EstimateResult] = []
        energy_samples_mwh: list[float] | None = None
        start = start or datetime.now(UTC)
        transfer = JobTransfer(self._registry, self._estimator, job, start)
        for entry in self._candidates(
            job, use_spot, region_pin, on_region_skip, require_mapping=True, regions=regions,
        ):
            if energy_samples_mwh is None:
                energy_samples_mwh = self._estimator.sample_energy_mwh(job)
            row = self._estimator.estimate_region(
                job,
                entry.provider,
                entry.region_code,
                entry.wt_regions,
                entry.confidence,
                use_spot=use_spot,
                energy_samples_mwh=energy_samples_mwh,
                start=start,
            )
            estimates.append(_with_move(row, transfer.to(entry.region_code)))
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
        spec = aws_instance_for_job(job)
        assert spec is not None

        offer = self._cheapest_on_demand(job, region_pin)
        if offer is None:
            return ImmediateBaseline(start, detail="no eligible priced on-demand region")
        entry, hourly_usd = offer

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
        except (WattTimeError, ValueError, KeyError, TypeError, OverflowError):
            detail = "baseline forecast unavailable or incomplete"
        return ImmediateBaseline(
            start, region=entry.region_code, instance_type=spec.instance_type, hourly_usd=hourly_usd,
            price_source=self._prices.label(use_spot=False),
            forecast_end_utc=end, co2_kg=carbon, forecast=forecast, detail=detail,
            cost_usd=hourly_usd * job.duration_hours if job.has_duration_estimate else None,
            forecast_source="WattTime" if forecast is not None else None,
        )

    def _normal_on_demand_usd(
        self, job: JobSpec, request: RankingRequest, start: datetime,
    ) -> float | None:
        region = request.normal_region
        if region is None:
            normal = self.normal_region(job, request.region_pin)
            region = normal[0] if normal else None
        if region is None or aws_job_estimate_unavailable(job):
            return None
        hourly_usd = self._prices.hourly_usd(job, region, use_spot=False)
        if hourly_usd is None or not self._move_is_priced(job, region):
            return None
        move = JobTransfer(self._registry, self._estimator, job, start).to(region)
        return hourly_usd * job.duration_hours + (move.cost_usd if move else 0.0)

    def _move_is_priced(self, job: JobSpec, region: str) -> bool:
        """Whether every source elsewhere has a known size and price; true with no data."""
        return all(
            source.region == region
            or (source.size_gb is not None and packaged_transfer_prices().usd(source.region, region) is not None)
            for source in job.data
        )

    def normal_region(self, job: JobSpec, region_pin: str | None = None) -> tuple[str, str] | None:
        """Where the job would run with no carbon-aware choice, and why."""
        def cheapest() -> str | None:
            offer = None if aws_job_estimate_unavailable(job) else self._cheapest_on_demand(job, None)
            return offer[0].region_code if offer else None

        return NormalRegionRule().choose(region_pin, job.data_region, cheapest)

    def _cheapest_on_demand(
        self, job: JobSpec, region_pin: str | None,
    ) -> tuple[CloudRegionEntry, float] | None:
        # _candidates only yields regions that have a price.
        offers = [
            (entry, self._prices.hourly_usd(job, entry.region_code, use_spot=False))
            for entry in self._candidates(job, False, region_pin)
        ]
        return min(offers, key=lambda offer: (offer[1], offer[0].region_code), default=None)

    def _candidates(
        self,
        job: JobSpec,
        use_spot: bool,
        region_pin: str | None,
        on_region_skip: Callable[[str, str], None] | None = None,
        *,
        require_mapping: bool = False,
        regions: frozenset[str] | None = None,
    ) -> Iterator[CloudRegionEntry]:
        enabled_regions = (
            self._enabled_regions_provider.enabled_region_codes()
            if self._enabled_regions_provider is not None else None
        )
        allowed = frozenset({region_pin}) if region_pin else regions
        if region_pin and regions is not None:
            allowed &= regions
        quota_vcpus = aws_job_quota_vcpus(job)
        for entry in self._registry.all_regions():
            if not is_plannable_aws_region(entry, allowed, require_mapping=require_mapping):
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
        spec = aws_instance_for_job(job)
        if self._prices.hourly_usd(job, entry.region_code, use_spot=use_spot) is None:
            instance = spec.instance_type if spec else job.gpu_type
            return f"no AWS price for {instance} in {entry.region_code}"
        if self._quota_checker is not None and quota_vcpus is not None:
            quota = self._quota_checker.check_gpu_quota(
                entry.region_code, quota_vcpus,
                gpu_type=job.gpu_type, use_spot=use_spot,
            )
            if not quota.allowed:
                return quota.reason
        if self._availability_checker is not None and spec is not None:
            offering = self._availability_checker.check_instance_offering(entry.region_code, spec.instance_type)
            if not offering.available:
                return offering.reason
        return None
