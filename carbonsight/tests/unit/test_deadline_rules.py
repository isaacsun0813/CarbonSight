"""The deadline rules: normal region, clean Spot, on-demand start."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from carbonsight_core.cloud.aws.prices import packaged_prices
from carbonsight_core.data_transfer import DataMove
from carbonsight_core.heuristics.normal_region import NormalRegionRule
from carbonsight_core.heuristics.on_demand_start import GreenestStart
from carbonsight_core.heuristics.spot_region import GreenestCleanSpot
from carbonsight_core.models import JobSpec
from carbonsight_core.planning import (
    DynamicJob,
    JobMode,
    PlanCandidate,
    PlanConstraints,
    RegionPlanInput,
    plan_dynamic_job,
)

T0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)


@pytest.mark.parametrize(("pinned", "data", "cheapest", "expected"), [
    ("eu-west-1", "us-east-1", "us-west-2", ("eu-west-1", "pinned in your job")),
    (None, "us-east-1", "us-west-2", ("us-east-1", "where your data is")),
    (None, None, "us-west-2", ("us-west-2", "cheapest on-demand region")),
    (None, None, None, None),
])
def test_normal_region_order(pinned, data, cheapest, expected) -> None:
    assert NormalRegionRule().choose(pinned, data, lambda: cheapest) == expected


@pytest.mark.parametrize(("options", "normal", "expected"), [
    ([("a", 3.0), ("b", 2.0)], 2.5, "b"),
    ([("a", 3.0)], 2.5, None),
    ([("a", 2.5)], 2.5, "a"),
    ([("b", 2.0), ("a", 2.0)], None, "b"),
    ([("a", None), ("b", 9.0)], None, "b"),
])
def test_dirtier_spot_is_never_chosen(options, normal, expected) -> None:
    assert GreenestCleanSpot().choose(options, normal) == expected


def _option(start_hours: float, carbon: float, *, complete: bool = True) -> PlanCandidate:
    start = T0 + timedelta(hours=start_hours)
    return PlanCandidate(
        cloud_region="us-east-1", mode=JobMode.ON_DEMAND, start_utc=start, finish_utc=start,
        cost_usd=1.0, carbon_kg=carbon, utility=0.0, moer_lb_per_mwh=0.0, carbon_complete=complete,
    )


def test_a_later_start_needs_a_forecast_for_its_whole_window() -> None:
    now, later = _option(0, 5.0, complete=False), _option(1, 1.0, complete=False)
    assert GreenestStart().choose([now, later], T0) == now
    covered = _option(2, 2.0)
    assert GreenestStart().choose([now, later, covered], T0) == covered


def _region(code: str, values: list[float], move: DataMove | None = None) -> RegionPlanInput:
    """Hourly forecast; the last value holds for the rest of three days."""
    values = values + [values[-1]] * (72 - len(values))
    points = [
        {"point_time": (T0 + timedelta(hours=hour)).isoformat(), "value": value}
        for hour, value in enumerate(values)
    ]
    return RegionPlanInput(code, [(code, 1.0)], points, forecast_period_seconds=3600.0, move=move)


def _job(hours: float) -> JobSpec:
    return JobSpec(gpu_type="H100", gpu_count=8, duration_hours=hours)


def _constraints(deadline_hours: float, **kwargs) -> PlanConstraints:
    return PlanConstraints(
        deadline_utc=T0 + timedelta(hours=deadline_hours), now_utc=T0, cold_start_hours=0.5, **kwargs,
    )


def _first_decision(dyn: DynamicJob):
    return dyn.decide(dyn.make_initial_state())


@pytest.mark.parametrize(("work", "deadline"), [(2, 4), (2, 12), (8, 24), (8, 32)])
def test_clean_spot_is_taken_at_once(work, deadline) -> None:
    normal = _region("us-east-1", [500.0])
    dyn = DynamicJob(
        _job(work), _constraints(deadline), [normal, _region("us-west-2", [100.0])], [],
        normal=normal, checkpointed=True,
    )
    decision = _first_decision(dyn)
    assert (decision.chosen.region, decision.chosen.mode) == ("us-west-2", JobMode.SPOT)


def test_data_transfer_carbon_can_make_a_green_region_lose() -> None:
    normal = _region("us-east-1", [500.0])
    far = _region("us-west-2", [400.0], DataMove(1.0, 0.0, 1000.0))
    dyn = DynamicJob(_job(4), _constraints(12), [normal, far], [], normal=normal, checkpointed=True)
    assert _first_decision(dyn).chosen.region == "us-east-1"


@pytest.mark.parametrize(("deadline", "mode", "on_demand"), [
    (18.5, JobMode.SPOT, False),
    (16.0, JobMode.ON_DEMAND, True),
])
def test_spot_without_checkpoints_needs_time_to_start_over(deadline, mode, on_demand) -> None:
    dyn = DynamicJob(_job(8), _constraints(deadline), [_region("us-east-1", [500.0])], [])
    decision = _first_decision(dyn)
    assert decision.chosen.mode == mode
    assert ("--checkpoint" in decision.reason) is on_demand


def test_no_clean_spot_waits_until_one_could_no_longer_recover() -> None:
    normal = _region("us-east-1", [100.0])
    dyn = DynamicJob(
        _job(4), _constraints(12), [_region("us-west-2", [500.0])], [], normal=normal, checkpointed=True,
    )
    state = dyn.make_initial_state()
    assert dyn.decide(state).chosen is None
    assert dyn.decide(replace(state, now_utc=T0 + timedelta(hours=6))).chosen is None
    later = dyn.decide(replace(state, now_utc=T0 + timedelta(hours=7)))
    assert later.chosen.mode == JobMode.ON_DEMAND and later.safety_net


@pytest.mark.parametrize(("values", "deadline", "start_hour"), [
    ([500.0] * 6 + [100.0] * 8 + [500.0], 24.0, 6),
    ([500.0], 24.0, 0),
    ([500.0] * 6 + [100.0] * 8 + [500.0], 9.0, 0),
])
def test_on_demand_only_starts_in_the_greenest_hour(values, deadline, start_hour) -> None:
    result = plan_dynamic_job(_job(8), _constraints(deadline, allow_spot=False), [_region("us-east-1", values)])
    assert result.deadline_met
    launch = next(e for e in result.events if e.mode == JobMode.ON_DEMAND)
    # The launch event is stamped when the half-hour cold start ends.
    assert launch.time_utc == T0 + timedelta(hours=start_hour + 0.5)


def test_the_cost_limit_still_drops_a_clean_dear_region() -> None:
    regions = [_region("us-west-1", [10.0]), _region("us-east-1", [900.0])]
    dyn = DynamicJob(_job(4), _constraints(12, allow_spot=False), regions, [])
    assert _first_decision(dyn).chosen.region == "us-east-1"


def test_on_demand_only_is_accepted_when_every_region_needs_a_copy() -> None:
    move = DataMove(1.0, 0.1, 1.0)
    regions = [_region("us-east-1", [500.0], move), _region("us-west-2", [400.0], move)]
    result = plan_dynamic_job(_job(8), _constraints(8 + 24.3, allow_spot=False), regions)
    assert result.deadline_met and result.initial_launch is not None


@pytest.mark.parametrize(("deadline", "region"), [(12.9, "us-east-1"), (18.0, "us-west-2")])
def test_a_long_copy_needs_time_to_copy_again_after_a_reclaim(deadline, region) -> None:
    normal = _region("us-east-1", [500.0])
    far = _region("us-west-2", [100.0], DataMove(1.0, 4.0, 1.0))
    dyn = DynamicJob(_job(8), _constraints(deadline), [normal, far], [], normal=normal, checkpointed=True)
    assert _first_decision(dyn).chosen.region == region


@pytest.mark.parametrize(("deadline", "mode"), [(17.05, JobMode.ON_DEMAND), (17.1, JobMode.SPOT)])
def test_spot_leaves_time_to_notice_a_reclaim(deadline, mode) -> None:
    dyn = DynamicJob(_job(8), _constraints(deadline), [_region("us-east-1", [500.0])], [])
    assert _first_decision(dyn).chosen.mode == mode


def test_a_move_with_unknown_carbon_is_not_called_clean() -> None:
    normal = _region("us-east-1", [500.0])
    far = _region("us-west-2", [100.0], DataMove(1.0, 0.0, None))
    dyn = DynamicJob(_job(4), _constraints(12), [normal, far], [], normal=normal, checkpointed=True)
    assert _first_decision(dyn).chosen.region == "us-east-1"


@pytest.mark.parametrize(("checkpointed", "kept"), [(True, 0.75), (False, 0.0)])
def test_preemption_without_checkpoints_loses_the_progress(checkpointed, kept) -> None:
    dyn = DynamicJob(
        _job(4), _constraints(24), [_region("us-east-1", [500.0])], [],
        simulate_preemption=False, checkpointed=checkpointed,
    )
    state = dyn.launch_instance(dyn.make_initial_state(), _first_decision(dyn))
    state = dyn.advance_work(state, 1.0)
    assert dyn.advance_work(state, 0.0, preempted=True).progress_hours == kept


@pytest.mark.parametrize(("premium", "region"), [(math.inf, "us-west-2"), (0.20, "us-east-1")])
def test_start_up_does_not_drop_a_region_the_ranking_already_passed(premium, region) -> None:
    hourly = packaged_prices().hourly_usd(_job(4), "us-east-1", use_spot=False)
    # 19.9% over on work plus the move, which is what the ranking compares; more with start-up.
    move = DataMove(0.199 * hourly * 4, 0.5, 0.0)
    regions = [_region("us-east-1", [500.0]), _region("us-west-2", [100.0], move)]
    constraints = _constraints(12, allow_spot=False, max_cost_premium=premium)
    assert _first_decision(DynamicJob(_job(4), constraints, regions, [])).chosen.region == region
