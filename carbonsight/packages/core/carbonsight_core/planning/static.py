"""Experimental one-shot advisory planner: brute-force over region x start x mode.

This planner is exposed by ``carbonsight plan-static`` but is not used by the
``run`` launch path.
"""

from collections.abc import Sequence
from datetime import datetime

from carbonsight_core.cloud.aws.prices import PriceTable, packaged_prices
from carbonsight_core.models import JobSpec
from carbonsight_core.planning.constraints import (
    filter_by_priority,
    finish_time,
    pick_best_candidate,
)
from carbonsight_core.planning.types import (
    JobMode,
    PlanCandidate,
    PlanConstraints,
    PlanResult,
    RegionPlanInput,
)
from carbonsight_core.planning.utility import (
    calc_utility,
    carbon_rate_kg_per_hr,
    cheapest_ondemand_rate,
    deadline_pressure,
    forecast_window_carbon,
    move_co2_kg,
    move_usd,
    parse_forecast_utc,
    priced_regions,
    progress_value,
    startup_hours,
)


def enumerate_candidates(
    job: JobSpec,
    constraints: PlanConstraints,
    regions: list[RegionPlanInput],
    *,
    starts: Sequence[datetime] | None = None,
    prices: PriceTable | None = None,
) -> list[PlanCandidate]:
    """Build all (region, start_slot, mode) candidates with scores.

    ``starts`` defaults to each region's forecast points from now on.
    """
    job.require_duration_estimate()
    prices = prices or packaged_prices()
    regions = priced_regions(regions, job, prices)
    c_od_min = cheapest_ondemand_rate(regions, job, prices)
    candidates: list[PlanCandidate] = []

    for region in regions:
        if not region.forecast_points:
            continue
        startup = startup_hours(constraints, region)
        migration_usd = move_usd(region)
        move_kg = move_co2_kg(region)
        region_starts = starts if starts is not None else [
            t for p in region.forecast_points
            if (t := parse_forecast_utc(p["point_time"])) >= constraints.now_utc
        ]

        for t_s in region_starts:
            t_finish = finish_time(t_s, job.duration_hours, startup)
            carbon_kg, moer_lb, carbon_complete = forecast_window_carbon(job, region, t_s, t_finish)
            if move_kg is None:
                carbon_complete = False
            else:
                carbon_kg += move_kg
            remaining_time = (constraints.deadline_utc - t_s).total_seconds() / 3600.0
            theta = deadline_pressure(job.duration_hours, remaining_time)
            elapsed = (t_s - constraints.now_utc).total_seconds() / 3600.0
            theta_bar = job.duration_hours / max(elapsed + job.duration_hours, 1e-9)
            v_t = progress_value(theta, theta_bar, c_od_min)
            carb_rate = carbon_rate_kg_per_hr(job, moer_lb)

            for mode in (JobMode.SPOT, JobMode.ON_DEMAND):
                use_spot = mode == JobMode.SPOT
                if use_spot and not constraints.allow_spot:
                    continue
                hourly_usd = prices.hourly_usd(job, region.cloud_region, use_spot=use_spot)
                if hourly_usd is None:
                    continue
                # The machine is billed while it starts and copies the data, not only while it works.
                compute_usd = hourly_usd * (job.duration_hours + startup)
                cost_usd = compute_usd + migration_usd
                cost_rate = compute_usd / job.duration_hours if job.duration_hours > 0 else hourly_usd
                utility = calc_utility(
                    v_t,
                    cost_rate,
                    carb_rate,
                    mode,
                    expected_lifetime_hours=job.duration_hours,
                    # cost_rate already includes start-up, so lowering eta would charge it twice.
                    cold_start_hours=0.0,
                    migration_usd=migration_usd,
                    lambda_co2_usd_per_kg=constraints.lambda_co2_usd_per_kg,
                )
                candidates.append(
                    PlanCandidate(
                        cloud_region=region.cloud_region,
                        mode=mode,
                        start_utc=t_s,
                        finish_utc=t_finish,
                        cost_usd=cost_usd,
                        carbon_kg=carbon_kg,
                        carbon_complete=carbon_complete,
                        utility=utility,
                        moer_lb_per_mwh=moer_lb,
                        migration_usd=migration_usd,
                    )
                )

    return candidates


def plan_static_job(
    job: JobSpec,
    constraints: PlanConstraints,
    regions: list[RegionPlanInput],
    *,
    prices: PriceTable | None = None,
) -> PlanResult:
    """Enumerate, filter by priority, return best candidate."""
    all_candidates = enumerate_candidates(job, constraints, regions, prices=prices)
    feasible, filtered_out = filter_by_priority(all_candidates, constraints)
    best = pick_best_candidate(feasible)
    return PlanResult(best=best, feasible=feasible, filtered_out=filtered_out)
