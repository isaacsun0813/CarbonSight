from __future__ import annotations

import math

from carbonsight_core.data_transfer import TransferEstimator
from carbonsight_core.estimator.carbon_model import (
    MAX_MOER_GAP_SECONDS,
    JobCarbonEstimator,
    sample_period,
)
from carbonsight_core.mapping.registry import Registry
from carbonsight_core.models import JobSpec
from carbonsight_core.planning.types import PlanConstraints, RegionPlanInput
from carbonsight_core.planning.utility import parse_forecast_utc
from carbonsight_core.watttime import MAX_FORECAST_HOURS, WattTimeClient, WattTimeError


def build_region_plan_inputs(
    registry: Registry,
    watt_time: WattTimeClient,
    job: JobSpec,
    constraints: PlanConstraints,
    region_codes: list[str] | frozenset[str] | None = None,
) -> list[RegionPlanInput]:
    """
    Fetch MOER forecast per AWS region for dynamic/static planning.

    Combines mixture mappings using the same weighted-MOER calculation as
    ``JobCarbonEstimator``. Skips regions without mapping or on WattTime errors.
    """
    job.require_duration_estimate()
    horizon_hours = math.ceil(
        (constraints.deadline_utc - constraints.now_utc).total_seconds() / 3600.0
        + job.duration_hours
    )
    horizon_hours = max(1, min(horizon_hours, MAX_FORECAST_HOURS))
    allowed = frozenset(region_codes) if region_codes else None
    inputs: list[RegionPlanInput] = []
    transfer = TransferEstimator(registry, JobCarbonEstimator(watt_time)).for_job(
        job, constraints.now_utc,
    )

    for entry in registry.iter_plannable_aws_regions(allowed):
        try:
            forecasts = [
                (
                    weight,
                    watt_time.get_forecast(wt_region, horizon_hours=horizon_hours),
                )
                for wt_region, weight in entry.wt_regions
            ]
        except WattTimeError:
            continue
        values_by_region = [
            (weight, {
                point["point_time"]: float(point["value"])
                for point in forecast.get("data", [])
                if point.get("value") is not None and math.isfinite(float(point["value"]))
            })
            for weight, forecast in forecasts
        ]
        if not values_by_region:
            continue
        point_times = set.intersection(*(set(values) for _, values in values_by_region))
        if not point_times:
            continue
        points = [
            {
                "point_time": point_time,
                "value": sum(
                    weight * values[point_time]
                    for weight, values in values_by_region
                ),
            }
            for point_time in point_times
        ]
        points.sort(key=lambda p: p["point_time"])
        first = parse_forecast_utc(points[0]["point_time"])
        if (first - constraints.now_utc).total_seconds() > MAX_MOER_GAP_SECONDS:
            continue
        try:
            periods = [sample_period(forecast) for _, forecast in forecasts]
            common_period = min(periods) if all(math.isfinite(period) and period > 0 for period in periods) else None
        except (TypeError, ValueError, OverflowError):
            common_period = None
        inputs.append(
            RegionPlanInput(
                cloud_region=entry.region_code,
                watttime_regions=list(entry.wt_regions),
                forecast_points=points,
                mapping_confidence=entry.s_source,
                forecast_period_seconds=common_period,
                move=transfer.to(entry.region_code),
            )
        )
    return inputs
