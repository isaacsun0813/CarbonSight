"""Unit tests for dynamic scheduler skeleton."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from carbonsight_core.cloud.aws.prices import packaged_prices
from carbonsight_core.data_transfer import DataMove
from carbonsight_core.models import JobSpec
from carbonsight_core.planning import (
    DynamicJob,
    JobMode,
    PlanConstraints,
    RegionPlanInput,
    SchedulerCandidate,
    make_runtime_state,
    pick_next_state,
    safety_net_triggered,
)


def _constraints(t0: datetime, deadline_hours: float, total_work: float = 4.0) -> PlanConstraints:
    return PlanConstraints(
        deadline_utc=t0 + timedelta(hours=deadline_hours),
        now_utc=t0,
        cold_start_hours=0.5,
    )


class TestSafetyNet:
    def test_triggered_when_slack_low(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=4.0)
        constraints = _constraints(t0, deadline_hours=4.5)
        state = replace(
            make_runtime_state(
                job,
                constraints,
                region="us-east-1",
                mode=JobMode.SPOT,
                progress_hours=0.0,
            ),
            now_utc=t0 + timedelta(hours=0.5),
        )
        assert safety_net_triggered(state, constraints)

    def test_not_triggered_with_slack(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=4.0)
        constraints = _constraints(t0, deadline_hours=12.0)
        state = make_runtime_state(job, constraints, region="us-east-1", mode=JobMode.SPOT)
        assert not safety_net_triggered(state, constraints)


class TestPickNextState:
    def test_idle_picks_upgrade_when_utility_positive(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=2.0)
        constraints = _constraints(t0, deadline_hours=4.0)
        state = make_runtime_state(job, constraints, region="", mode=JobMode.IDLE)
        candidates = [
            SchedulerCandidate(
                region="us-west-2",
                mode=JobMode.SPOT,
                cost_rate_usd_per_hr=1.0,
                carbon_rate_kg_per_hr=0.1,
                expected_lifetime_hours=2.0,
            ),
        ]
        decision = pick_next_state(state, constraints, candidates, c_od_min=4.0)
        assert not decision.safety_net
        assert decision.chosen is not None
        assert decision.chosen.mode == JobMode.SPOT

    def test_no_change_when_no_improvement(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=2.0)
        constraints = _constraints(t0, deadline_hours=12.0)
        state = make_runtime_state(
            job,
            constraints,
            region="us-east-1",
            mode=JobMode.SPOT,
            progress_hours=0.5,
        )
        candidates = [
            SchedulerCandidate(
                region="us-east-1",
                mode=JobMode.SPOT,
                cost_rate_usd_per_hr=100.0,
                carbon_rate_kg_per_hr=50.0,
                expected_lifetime_hours=2.0,
            ),
        ]
        decision = pick_next_state(state, constraints, candidates, c_od_min=4.0)
        assert decision.chosen is None


def _plan_input(t0: datetime, region: str, moer: float, move: DataMove | None = None) -> RegionPlanInput:
    points = [
        {"point_time": (t0 + timedelta(hours=hour)).isoformat(), "value": moer} for hour in range(24)
    ]
    return RegionPlanInput(
        region, [(region, 1.0)], points, forecast_period_seconds=3600.0, move=move,
    )


def _safety_net_choice(*regions: RegionPlanInput, deadline_hours: float = 4.5) -> str:
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    job = JobSpec(gpu_type="H100", gpu_count=8, duration_hours=4.0)
    dyn = DynamicJob(job, _constraints(t0, deadline_hours), list(regions), [])
    decision = dyn.decide(replace(dyn.make_initial_state(), now_utc=t0))
    assert decision.safety_net and decision.chosen is not None
    assert decision.chosen.mode == JobMode.ON_DEMAND
    return decision.chosen.region


class TestSafetyNetChoice:
    T0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)

    def test_takes_the_cheapest_on_demand_region(self) -> None:
        regions = [_plan_input(self.T0, "us-west-1", 100.0), _plan_input(self.T0, "us-east-1", 900.0)]
        assert _safety_net_choice(*regions) == "us-east-1"

    def test_the_data_move_counts_toward_the_cost(self) -> None:
        near = _plan_input(self.T0, "us-east-1", 900.0)
        far = _plan_input(self.T0, "us-east-2", 100.0, DataMove(50.0, 0.0, 0.0))
        assert _safety_net_choice(far, near) == "us-east-1"

    def test_the_data_move_counts_toward_the_deadline(self) -> None:
        dear = _plan_input(self.T0, "us-west-1", 900.0)
        far = _plan_input(self.T0, "us-east-1", 100.0, DataMove(0.0, 3.0, 0.0))
        assert _safety_net_choice(far, dear, deadline_hours=4.9) == "us-west-1"


def test_a_region_too_far_to_finish_in_time_is_not_launched() -> None:
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    job = JobSpec(gpu_type="H100", gpu_count=8, duration_hours=4.0)
    far = _plan_input(t0, "us-east-1", 100.0, DataMove(0.0, 10.0, 0.0))
    near = _plan_input(t0, "us-west-1", 900.0)
    dyn = DynamicJob(job, _constraints(t0, 8.0), [far, near], [])
    decision = dyn.decide(dyn.make_initial_state())
    assert decision.chosen is None or decision.chosen.region == "us-west-1"


@pytest.mark.parametrize(("co2_kg", "complete"), [(7.0, True), (None, False)])
def test_a_launch_pays_for_the_data_move(co2_kg: float | None, complete: bool) -> None:
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    job = JobSpec(gpu_type="H100", gpu_count=8, duration_hours=4.0)

    def launch(move: DataMove | None):
        dyn = DynamicJob(job, _constraints(t0, 4.5 + 2 * (move.hours if move else 0)),
                         [_plan_input(t0, "us-east-1", 100.0, move)], [])
        state = dyn.make_initial_state()
        after = dyn.fallback_to_ondemand(state, dyn.decide(state), run_to_completion=False)
        return dyn, after

    _, plain = launch(None)
    dyn, moved = launch(DataMove(30.0, 2.0, co2_kg))
    rate = packaged_prices().hourly_usd(job, "us-east-1", use_spot=False)
    assert moved.now_utc - plain.now_utc == timedelta(hours=2)
    assert moved.cumulative_cost_usd - plain.cumulative_cost_usd == pytest.approx(30.0 + 2 * rate)
    assert moved.cumulative_carbon_kg > plain.cumulative_carbon_kg + (co2_kg or 0.0)
    assert dyn.forecast_coverage_complete is complete
