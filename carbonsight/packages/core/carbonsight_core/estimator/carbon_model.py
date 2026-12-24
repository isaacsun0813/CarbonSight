"""
Carbon estimator: E_IT_MWh, time-integrate MOER, Monte Carlo for mean/p10/p90.
Design: CO2_kg = (E_IT_MWh * MOER_lb_per_MWh) * 0.45359237; support mixture mapping.
Cooling and other facility overhead are excluded.
"""

import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import ceil, isclose, isfinite
from typing import Any

from carbonsight_core.cloud.aws.gpu_catalog import (
    aws_instance_for_job,
    aws_job_estimate_unavailable,
)
from carbonsight_core.cloud.aws.prices import PriceTable, packaged_prices
from carbonsight_core.estimator.power_model import (
    expected_it_power_w,
    gpu_power_notes,
    sample_power_params,
)
from carbonsight_core.heuristics.long_jobs import LastDayExtrapolation, LongJobRule
from carbonsight_core.models import ActualRunResult, EstimateResult, JobSpec
from carbonsight_core.watttime import (
    LB_TO_KG as LB_TO_KG,
)
from carbonsight_core.watttime import (
    MAX_FORECAST_HOURS,
    SUPPORTED_MOER_UNIT,
    ForecastSource,
    WattTimeAuthError,
    WattTimeClient,
    WattTimeError,
    assert_moer_units,
)

MONTE_CARLO_SAMPLES = 1000
MOER_PERIOD_SECONDS = 300
MAX_MOER_GAP_SECONDS = 300


def it_mwh(p_it_w: float, duration_hours: float) -> float:
    """IT energy in MWh; cooling and other facility overhead are excluded."""
    return p_it_w * duration_hours / 1_000_000.0


def time_weighted_moer(
    points: list[dict[str, Any]],
    actual_start: datetime,
    actual_end: datetime,
    *,
    period_seconds: float | None = None,
    max_gap_seconds: float | None = None,
) -> float:
    """Compute time-weighted average MOER (lb/MWh) over [actual_start, actual_end].

    Each data point covers the interval from its timestamp to the next point's
    timestamp. The first and last intervals are clipped to actual_start/actual_end.
    If only one point, its value is used directly.

    The average is over the covered time. More than ``max_gap_seconds`` of uncovered
    time raises; the default allows none when ``period_seconds`` is given.
    """
    if period_seconds is None and len(points) == 1:
        return float(points[0]["value"])
    total_seconds = (actual_end - actual_start).total_seconds()
    if period_seconds is not None and (not isfinite(period_seconds) or period_seconds <= 0):
        raise ValueError("invalid MOER sample period")
    if max_gap_seconds is None:
        max_gap_seconds = 0.0 if period_seconds is not None else MAX_MOER_GAP_SECONDS

    def point_time(point: dict[str, Any]) -> datetime:
        dt = datetime.fromisoformat(point["point_time"])
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    samples = sorted((point_time(p), float(p["value"])) for p in points)
    weighted_sum = covered = 0.0
    for index, (time, value) in enumerate(samples):
        next_time = samples[index + 1][0] if index + 1 < len(samples) else actual_end
        if period_seconds is not None:
            next_time = min(next_time, time + timedelta(seconds=period_seconds))
        overlap = (min(next_time, actual_end) - max(time, actual_start)).total_seconds()
        if overlap > 0:
            if period_seconds is not None and not isfinite(value):
                raise ValueError("invalid MOER sample")
            weighted_sum += value * overlap
            covered += overlap
    if covered <= 0 or total_seconds - covered > max_gap_seconds + 1e-6:
        raise ValueError("incomplete MOER coverage")
    return weighted_sum / covered


def _weighted_window_moer(
    mappings: list[tuple[str, float]],
    load: Callable[[str], tuple[list[dict[str, Any]], float | None]],
    start: datetime,
    end: datetime,
    *,
    strict: bool,
    max_gap_seconds: float | None = None,
) -> float:
    if strict and (
        any(not isfinite(weight) or weight < 0 for _, weight in mappings)
        or not isclose(sum(weight for _, weight in mappings), 1.0)
    ):
        raise ValueError("missing or invalid WattTime mapping")
    total = 0.0
    for region, weight in mappings:
        if strict and weight == 0:
            continue
        points, period = load(region)
        if not points:
            raise ValueError(f"no MOER data for {region}")
        total += weight * time_weighted_moer(
            points, start, end, period_seconds=period, max_gap_seconds=max_gap_seconds,
        )
    return total


def sample_period(data: dict[str, Any]) -> float:
    meta = data.get("meta") or {}
    return float(data.get(
        "data_point_period_seconds", meta.get("data_point_period_seconds", MOER_PERIOD_SECONDS),
    ))


def _forecast_issuance(value: object, decision: datetime) -> datetime:
    if not isinstance(value, str):
        raise ValueError("missing forecast issuance time")
    issued = datetime.fromisoformat(value)
    if issued.tzinfo is None or issued > decision:
        raise ValueError("forecast issuance is unverified or after decision time")
    return issued


OBSERVED_TASK_WINDOW = "observed task window"
OBSERVED_EXECUTION_SEGMENTS = "observed execution segments"


@dataclass(frozen=True, slots=True)
class ObservedTotals:
    duration_hours: float | None = None
    cost_usd: float | None = None
    co2_kg: float | None = None


ObservedSegment = tuple[str, str, datetime | None, datetime | None]


def observed_duration_hours(segments: Sequence[ObservedSegment]) -> float | None:
    if not segments:
        return None
    seconds = 0.0
    previous_end = None
    for _, _, start, end in segments:
        if (
            start is None or end is None or start.tzinfo is None or end.tzinfo is None
            or end <= start or (previous_end is not None and start < previous_end)
        ):
            return None
        seconds += (end - start).total_seconds()
        previous_end = end
    return seconds / 3600


class JobCarbonEstimator:
    """Forecast and actual CO₂ for a job using one WattTime client (token cache is per-client).

    ``forecast_hours`` is how much of each forecast is used; actual totals need a ``WattTimeClient``.
    """

    __slots__ = ("_watt_time", "_long_jobs", "_prices", "_forecast_hours")

    def __init__(
        self, watt_time: ForecastSource, *, long_jobs: LongJobRule = LastDayExtrapolation(),
        prices: PriceTable | None = None, forecast_hours: int = MAX_FORECAST_HOURS,
    ) -> None:
        self._watt_time = watt_time
        self._forecast_hours = forecast_hours
        self._long_jobs = long_jobs
        self._prices = prices or packaged_prices()

    @staticmethod
    def sample_energy_mwh(job: JobSpec, rng: random.Random | None = None) -> list[float]:
        rng = rng or random.Random()
        return [
            it_mwh(sample_power_params(job, rng).p_it_w, job.duration_hours)
            for _ in range(MONTE_CARLO_SAMPLES)
        ]

    def _weighted_forecast_moer_lb_per_mwh(
        self,
        watttime_regions: list[tuple[str, float]],
        start: datetime,
        hours: float,
    ) -> float:
        """Average forecast MOER over a job of ``hours`` beginning at ``start``."""
        forecasts: dict[str, tuple[list[dict[str, Any]], float]] = {}

        def load(region: str) -> tuple[list[dict[str, Any]], float]:
            if region not in forecasts:
                data = self._watt_time.get_forecast(
                    region, horizon_hours=min(ceil(hours) + 1, MAX_FORECAST_HOURS),
                )
                forecasts[region] = (data.get("data") or [], sample_period(data))
            return forecasts[region]

        def average(window_start: datetime, window_end: datetime) -> float:
            return _weighted_window_moer(
                watttime_regions, load, window_start, window_end,
                strict=True, max_gap_seconds=MAX_MOER_GAP_SECONDS,
            )

        forecast_hours = min(hours, self._forecast_hours)
        forecast_end = start + timedelta(hours=forecast_hours)
        forecast_moer = average(start, forecast_end)
        if hours <= self._forecast_hours:
            return forecast_moer
        tail_moer = average(*self._long_jobs.reference_window(start, forecast_end))
        return (forecast_moer * forecast_hours + tail_moer * (hours - forecast_hours)) / hours

    def estimate_region(
        self,
        job: JobSpec,
        cloud: str,
        cloud_region: str,
        watttime_regions: list[tuple[str, float]],
        mapping_confidence: float,
        *,
        moer_override: float | None = None,
        rng: random.Random | None = None,
        use_spot: bool = False,
        energy_samples_mwh: list[float] | None = None,
        start: datetime | None = None,
    ) -> EstimateResult:
        """
        Monte Carlo carbon + cost estimate for one cloud region (forecast MOER, sampled power).

        Refuses to compute kg if WattTime units are not lbs_co2_per_mwh (unit gate).
        """
        if energy_samples_mwh is None:
            energy_samples_mwh = self.sample_energy_mwh(job, rng)
        if not energy_samples_mwh:
            raise ValueError("energy_samples_mwh must not be empty")

        mean_kg = p10 = p90 = missing_reason = None
        try:
            moer_lb = (
                moer_override if moer_override is not None
                else self._weighted_forecast_moer_lb_per_mwh(
                    watttime_regions, start or datetime.now(UTC), job.duration_hours,
                )
            )
        except WattTimeAuthError:
            raise
        except (WattTimeError, ValueError, KeyError, IndexError, TypeError) as err:
            missing_reason = str(err) or type(err).__name__
        else:
            samples_kg = sorted(
                WattTimeClient.moer_lb_per_mwh_to_kg_co2(moer_lb, energy) for energy in energy_samples_mwh
            )
            n = len(samples_kg)
            mean_kg = sum(samples_kg) / n
            p10 = samples_kg[int(0.10 * n)]
            p90 = samples_kg[int(0.90 * n)]

        cost_usd = None
        # A job with a known instance has a price, even where its totals are withheld after a run.
        cost_missing_reason = (
            aws_job_estimate_unavailable(job) if aws_instance_for_job(job) is None else None
        )
        if cost_missing_reason is None:
            hourly_usd = self._prices.hourly_usd(job, cloud_region, use_spot=use_spot)
            if hourly_usd is None:
                raise ValueError(f"no AWS price for {job.gpu_type}:{job.gpu_count} in {cloud_region}")
            cost_usd = hourly_usd * job.duration_hours

        return EstimateResult(
            cloud=cloud,
            cloud_region=cloud_region,
            watttime_regions=watttime_regions,
            expected_cost_usd=cost_usd,
            cost_missing_reason=cost_missing_reason,
            expected_co2_kg_mean=mean_kg,
            expected_co2_kg_p10=p10,
            expected_co2_kg_p90=p90,
            carbon_missing_reason=missing_reason,
            mapping_confidence=mapping_confidence,
            notes=[
                f"cost:{self._prices.label(use_spot=use_spot)}" if cost_missing_reason is None
                else f"cost:unknown; {cost_missing_reason}"
            ] + gpu_power_notes(job) + ([] if job.has_duration_estimate else ["estimate:one_hour_comparison; runtime unknown"]),
        )

    def capture_forecast(
        self, mappings: list[tuple[str, float]], start: datetime, end: datetime,
    ) -> str:
        hours = (end - start).total_seconds() / 3600
        if hours <= 0:
            raise ValueError("forecast window must be positive")
        grids = []
        for region, weight in mappings:
            if not isfinite(weight) or weight < 0:
                raise ValueError("invalid WattTime mapping weight")
            if weight == 0:
                continue
            data = self._watt_time.get_forecast(region, horizon_hours=min(ceil(hours) + 1, MAX_FORECAST_HOURS))
            assert_moer_units(data)
            meta = data.get("meta") or {}
            issued = _forecast_issuance(meta.get("generated_at", data.get("generated_at")), start)
            points = data.get("data") or []
            period = sample_period(data)
            if not points or not isfinite(period) or period <= 0:
                raise ValueError("missing forecast points or invalid sample period")
            samples = []
            for point in points:
                point_time = datetime.fromisoformat(point["point_time"])
                value = float(point["value"])
                if point_time.tzinfo is None or not isfinite(value):
                    raise ValueError("invalid forecast sample")
                samples.append({"point_time": point_time.isoformat(), "value": value})
            grids.append((region, weight, period, samples, issued.isoformat()))
        if not isclose(sum(weight for _, weight, *_ in grids), 1.0):
            raise ValueError("missing or invalid WattTime mapping")
        return json.dumps(grids)

    @staticmethod
    def forecast_window_carbon(job: JobSpec, forecast: str, start: datetime, end: datetime) -> float:
        hours = (end - start).total_seconds() / 3600
        if hours <= 0:
            raise ValueError("forecast window must be positive")
        mappings = []
        points_by_grid = {}
        for grid in json.loads(forecast):
            if not isinstance(grid, list) or len(grid) != 5:
                raise ValueError("forecast snapshot is missing grid or issuance data")
            region, weight, period, points, issued = grid
            _forecast_issuance(issued, start)
            if not isinstance(region, str) or not region or region in points_by_grid:
                raise ValueError("missing or duplicate forecast grid")
            if any(datetime.fromisoformat(point["point_time"]).tzinfo is None for point in points):
                raise ValueError("forecast sample timestamp lacks a timezone")
            mappings.append((region, weight))
            points_by_grid[region] = (points, float(period))
        moer = _weighted_window_moer(mappings, points_by_grid.__getitem__, start, end, strict=True)
        return WattTimeClient.moer_lb_per_mwh_to_kg_co2(moer, it_mwh(expected_it_power_w(job), hours))

    def observed_totals(
        self,
        job: JobSpec,
        mappings_by_region: Mapping[str, list[tuple[str, float]]],
        segments: Sequence[ObservedSegment],
    ) -> ObservedTotals:
        duration = observed_duration_hours(segments)
        if duration is None:
            return ObservedTotals()

        if aws_job_estimate_unavailable(job) or any(
            not region or mode not in {"spot", "on_demand"} for region, mode, _, _ in segments
        ):
            return ObservedTotals(duration_hours=duration)

        def total(values: Sequence[float | None]) -> float | None:
            present = [value for value in values if value is not None]
            return sum(present) if len(present) == len(values) else None

        results = [
            self.compute_actual_run(
                job, "aws", region, mappings_by_region.get(region, []), start, end, 0.0,
                use_spot=mode == "spot", require_coverage=True,
            )
            for region, mode, start, end in segments
            if start is not None and end is not None
        ]
        return ObservedTotals(
            duration_hours=duration,
            cost_usd=total([result.actual_cost_usd for result in results]),
            co2_kg=total([result.actual_co2_kg for result in results]),
        )

    def compute_actual_run(
        self,
        job: JobSpec,
        cloud: str,
        cloud_region: str,
        watttime_regions: list[tuple[str, float]],
        actual_start: datetime,
        actual_end: datetime,
        estimated_co2_kg: float,
        *,
        historical_moer_override: list[dict[str, Any]] | None = None,
        use_spot: bool = False,
        require_coverage: bool = False,
    ) -> ActualRunResult:
        """Integrate historical MOER over the run window; compare to the pre-run estimate mean."""
        if actual_end <= actual_start:
            raise ValueError(
                f"actual_end must be after actual_start: "
                f"{actual_start.isoformat()} >= {actual_end.isoformat()}"
            )

        actual_duration_hours = (actual_end - actual_start).total_seconds() / 3600
        period = MOER_PERIOD_SECONDS if require_coverage else None

        def load(region: str) -> tuple[list[dict[str, Any]], float | None]:
            query_start = actual_start - timedelta(seconds=period or 0)
            points = self._watt_time.get_historical(region, query_start, actual_end)
            if not points:
                raise ValueError(
                    f"No historical MOER data returned for region {region!r} "
                    f"between {actual_start.isoformat()} and {actual_end.isoformat()}"
                )
            return points, period

        actual_co2_kg = None
        try:
            if historical_moer_override is not None:
                if not historical_moer_override:
                    raise ValueError("historical_moer_override must not be empty")
                if require_coverage:
                    assert_moer_units({"units": SUPPORTED_MOER_UNIT, "data": historical_moer_override})
                avg_moer_lb = time_weighted_moer(
                    historical_moer_override, actual_start, actual_end, period_seconds=period,
                )
            else:
                avg_moer_lb = _weighted_window_moer(
                    watttime_regions, load, actual_start, actual_end, strict=require_coverage,
                )
            actual_co2_kg = WattTimeClient.moer_lb_per_mwh_to_kg_co2(
                avg_moer_lb, it_mwh(expected_it_power_w(job), actual_duration_hours),
            )
        except Exception:
            if not require_coverage:
                raise

        actual_cost_usd = None
        try:
            hourly_usd = self._prices.hourly_usd(job, cloud_region, use_spot=use_spot)
            if hourly_usd is not None:
                actual_cost_usd = hourly_usd * actual_duration_hours
            if require_coverage and actual_cost_usd is not None and (
                not isfinite(actual_cost_usd) or actual_cost_usd < 0
            ):
                actual_cost_usd = None
        except Exception:
            if not require_coverage:
                raise

        co2_savings_pct = (
            (estimated_co2_kg - actual_co2_kg) / estimated_co2_kg * 100
            if actual_co2_kg is not None and estimated_co2_kg > 0 else 0.0
        )

        return ActualRunResult(
            cloud=cloud,
            cloud_region=cloud_region,
            watttime_regions=watttime_regions,
            actual_start_utc=actual_start,
            actual_end_utc=actual_end,
            actual_duration_hours=actual_duration_hours,
            actual_co2_kg=actual_co2_kg,
            actual_cost_usd=actual_cost_usd,
            estimated_co2_kg=estimated_co2_kg,
            co2_savings_vs_estimate_pct=co2_savings_pct,
        )


def estimate_job_carbon_in_region(
    job: JobSpec,
    cloud: str,
    cloud_region: str,
    watttime_regions: list[tuple[str, float]],
    mapping_confidence: float,
    watt_time: WattTimeClient,
    *,
    moer_override: float | None = None,
    rng: random.Random | None = None,
    use_spot: bool = False,
) -> EstimateResult:
    """Backward-compatible wrapper around :class:`JobCarbonEstimator`."""
    return JobCarbonEstimator(watt_time).estimate_region(
        job,
        cloud,
        cloud_region,
        watttime_regions,
        mapping_confidence,
        moer_override=moer_override,
        rng=rng,
        use_spot=use_spot,
    )


def compute_actual_co2(
    job: JobSpec,
    cloud: str,
    cloud_region: str,
    watttime_regions: list[tuple[str, float]],
    actual_start: datetime,
    actual_end: datetime,
    wt: WattTimeClient,
    estimated_co2_kg: float,
    *,
    historical_moer_override: list[dict[str, Any]] | None = None,
    use_spot: bool = False,
) -> ActualRunResult:
    """Backward-compatible wrapper around :meth:`JobCarbonEstimator.compute_actual_run`."""
    return JobCarbonEstimator(wt).compute_actual_run(
        job,
        cloud,
        cloud_region,
        watttime_regions,
        actual_start,
        actual_end,
        estimated_co2_kg,
        historical_moer_override=historical_moer_override,
        use_spot=use_spot,
    )
