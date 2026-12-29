"""Unit tests for static job planner."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from carbonsight_core.cloud.aws.prices import packaged_prices
from carbonsight_core.data_transfer import DataMove
from carbonsight_core.heuristics.data_transfer import AssumedNetwork
from carbonsight_core.models import JobSpec
from carbonsight_core.planning import (
    JobMode,
    PlanConstraints,
    RegionPlanInput,
    build_region_plan_inputs,
    enumerate_candidates,
    filter_by_priority,
    it_mwh_for_duration,
    pick_best_candidate,
    plan_static_job,
)
from carbonsight_core.planning.dynamic import plan_dynamic_job

UTC = UTC


def _forecast(t0: datetime, values: list[float], step_min: int = 60) -> list[dict]:
    return [
        {"point_time": (t0 + timedelta(minutes=i * step_min)).isoformat(), "value": v}
        for i, v in enumerate(values)
    ]


def _constraints(
    t0: datetime,
    deadline_hours: float,
    *,
    carbon_budget_kg: float | None = None,
    max_cost_premium: float = 0.20,
    lambda_co2: float = 0.0,
) -> PlanConstraints:
    return PlanConstraints(
        deadline_utc=t0 + timedelta(hours=deadline_hours),
        now_utc=t0,
        carbon_budget_kg=carbon_budget_kg,
        max_cost_premium=max_cost_premium,
        lambda_co2_usd_per_kg=lambda_co2,
        cold_start_hours=0.0,
    )


class TestStaticPlannerDeadline:
    def test_rejects_late_finish(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=4.0)
        regions = [
            RegionPlanInput(
                cloud_region="us-east-1",
                watttime_regions=[("PJM_DC", 1.0)],
                forecast_points=_forecast(t0, [400.0] * 10),
            ),
        ]
        constraints = _constraints(t0, deadline_hours=3.0)
        result = plan_static_job(job, constraints, regions)
        assert result.best is None
        assert len(result.filtered_out["deadline"]) > 0

    def test_finds_feasible_within_deadline(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=2.0)
        regions = [
            RegionPlanInput(
                cloud_region="us-east-1",
                watttime_regions=[("PJM_DC", 1.0)],
                forecast_points=_forecast(t0, [400.0] * 8),
            ),
        ]
        constraints = _constraints(t0, deadline_hours=8.0)
        result = plan_static_job(job, constraints, regions)
        assert result.best is not None
        assert result.best.finish_utc <= constraints.deadline_utc


class TestStaticPlannerCarbonBudget:
    def test_carbon_budget_filters_dirty_now(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        dirty = RegionPlanInput(
            cloud_region="us-east-1",
            watttime_regions=[("PJM_DC", 1.0)],
            forecast_points=_forecast(t0, [2000.0] * 8),
            forecast_period_seconds=3600,
        )
        clean = RegionPlanInput(
            cloud_region="us-west-2",
            watttime_regions=[("PACW", 1.0)],
            forecast_points=_forecast(t0, [100.0] * 8),
            forecast_period_seconds=3600,
        )
        constraints = _constraints(t0, deadline_hours=8.0, carbon_budget_kg=5.0)
        result = plan_static_job(job, constraints, [dirty, clean])
        assert result.best is not None
        assert result.best.cloud_region == "us-west-2"


class TestStaticPlannerCostPremium:
    def test_cost_premium_filters_expensive_region(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        cheap = RegionPlanInput(
            cloud_region="us-east-1",
            watttime_regions=[("PJM_DC", 1.0)],
            forecast_points=_forecast(t0, [400.0] * 4),
        )
        expensive = RegionPlanInput(
            cloud_region="eu-west-2",
            watttime_regions=[("UK", 1.0)],
            forecast_points=_forecast(t0, [400.0] * 4),
        )
        constraints = _constraints(t0, deadline_hours=4.0, max_cost_premium=0.0)
        result = plan_static_job(job, constraints, [cheap, expensive])
        assert result.best is not None
        assert result.best.cloud_region == "us-east-1"


class TestStaticPlannerWait:
    def test_waiting_wins_when_moer_drops(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        values = [900.0, 900.0, 900.0, 200.0, 200.0, 200.0, 200.0]
        regions = [
            RegionPlanInput(
                cloud_region="us-east-1",
                watttime_regions=[("PJM_DC", 1.0)],
                forecast_points=_forecast(t0, values),
            ),
        ]
        constraints = _constraints(t0, deadline_hours=8.0, lambda_co2=1.0)
        result = plan_static_job(job, constraints, regions)
        assert result.best is not None
        assert result.best.start_utc > t0


class TestStaticPlannerLambda:
    def test_lambda_shifts_toward_greener_region(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        dirty_cheap = RegionPlanInput(
            cloud_region="us-east-1",
            watttime_regions=[("PJM_DC", 1.0)],
            forecast_points=_forecast(t0, [1500.0] * 4),
        )
        clean_costly = RegionPlanInput(
            cloud_region="us-west-2",
            watttime_regions=[("PACW", 1.0)],
            forecast_points=_forecast(t0, [100.0] * 4),
        )
        constraints_low = _constraints(t0, deadline_hours=4.0, max_cost_premium=1.0, lambda_co2=0.0)
        constraints_high = _constraints(t0, deadline_hours=4.0, max_cost_premium=1.0, lambda_co2=50.0)
        r_low = plan_static_job(job, constraints_low, [dirty_cheap, clean_costly])
        r_high = plan_static_job(job, constraints_high, [dirty_cheap, clean_costly])
        assert r_low.best is not None
        assert r_high.best is not None
        assert r_high.best.cloud_region == "us-west-2"


class TestStaticPlannerEmpty:
    def test_empty_feasible_returns_none(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=10.0)
        regions = [
            RegionPlanInput(
                cloud_region="us-east-1",
                watttime_regions=[("PJM_DC", 1.0)],
                forecast_points=_forecast(t0, [400.0] * 2),
            ),
        ]
        constraints = _constraints(t0, deadline_hours=2.0)
        result = plan_static_job(job, constraints, regions)
        assert result.best is None


class TestBuildRegionPlanInputs:
    def test_combines_watttime_mixture_forecasts(self) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        entry = SimpleNamespace(
            region_code="us-west-2",
            wt_regions=[("PACW", 0.25), ("NWPP", 0.75)],
            s_source=0.9,
        )
        registry = MagicMock()
        registry.iter_plannable_aws_regions.return_value = [entry]
        watt_time = MagicMock()
        watt_time.get_forecast.side_effect = [
            {"data": _forecast(t0, [100.0, 200.0])},
            {"data": _forecast(t0, [500.0, 600.0])},
        ]

        inputs = build_region_plan_inputs(
            registry,
            watt_time,
            JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0),
            _constraints(t0, deadline_hours=2.0),
        )

        assert len(inputs) == 1
        assert inputs[0].watttime_regions == entry.wt_regions
        assert [point["value"] for point in inputs[0].forecast_points] == [400.0, 500.0]
        assert [call.args[0] for call in watt_time.get_forecast.call_args_list] == ["PACW", "NWPP"]

    @pytest.mark.parametrize("second_points,expected_values", [
        ([{"point_time": "2026-01-01T09:00:00+00:00", "value": 600}], [500.0]),
        ([], []),
        ([{"point_time": "2026-01-01T10:00:00+00:00", "value": 600}], []),
        ([{"point_time": "2026-01-01T08:00:00+00:00"}], []),
        ([{"point_time": "2026-01-01T08:00:00+00:00", "value": float("nan")}], []),
    ])
    def test_mixture_requires_complete_grid_data(self, second_points, expected_values) -> None:
        t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        entry = SimpleNamespace(
            region_code="us-west-2", wt_regions=[("PACW", 0.25), ("NWPP", 0.75)],
            s_source=0.9,
        )
        registry = MagicMock()
        registry.iter_plannable_aws_regions.return_value = [entry]
        watt_time = MagicMock()
        watt_time.get_forecast.side_effect = [
            {"data": _forecast(t0, [100.0, 200.0])},
            {"data": second_points},
        ]
        inputs = build_region_plan_inputs(
            registry, watt_time,
            JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1),
            _constraints(t0 + timedelta(hours=1), deadline_hours=2),
        )
        actual = [point["value"] for region in inputs for point in region.forecast_points]
        assert actual == expected_values


class TestPlanningItEnergy:
    def test_it_energy_honors_observed_gpu_utilization(self) -> None:
        low = JobSpec(
            gpu_type="A100", gpu_count=1, duration_hours=1.0, gpu_utilization=0.1,
        )
        high = JobSpec(
            gpu_type="A100", gpu_count=1, duration_hours=1.0, gpu_utilization=0.9,
        )
        assert it_mwh_for_duration(high, 1.0) > it_mwh_for_duration(low, 1.0)


@pytest.mark.parametrize(("samples", "accepted"), [(8, True), (1, False)])
def test_budget_needs_a_forecast_that_covers_the_job(samples: int, accepted: bool) -> None:
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=2.0)
    region = RegionPlanInput(
        cloud_region="us-east-1", watttime_regions=[("PJM_DC", 1.0)],
        forecast_points=_forecast(t0, [100.0] * samples), forecast_period_seconds=3600,
    )
    constraints = _constraints(t0, deadline_hours=4.0, carbon_budget_kg=1e6)
    assert (plan_static_job(job, constraints, [region]).best is not None) is accepted
    assert plan_dynamic_job(job, constraints, [region]).carbon_budget_met is accepted


@pytest.mark.parametrize(("late_minutes", "kept"), [(5, 1), (6, 0)])
def test_region_whose_forecast_starts_late_is_skipped(late_minutes: int, kept: int) -> None:
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    registry = MagicMock()
    registry.iter_plannable_aws_regions.return_value = [SimpleNamespace(
        region_code="us-west-2", wt_regions=[("PACW", 1.0)], s_source=1.0,
    )]
    watt_time = MagicMock()
    watt_time.get_forecast.return_value = {
        "data": _forecast(t0 + timedelta(minutes=late_minutes), [100.0] * 4),
    }
    job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1)
    inputs = build_region_plan_inputs(registry, watt_time, job, _constraints(t0, deadline_hours=2))
    assert len(inputs) == kept


def test_start_up_and_copy_time_are_billed() -> None:
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    job = JobSpec(gpu_type="H100", gpu_count=8, duration_hours=2.0)
    region = RegionPlanInput(
        "us-east-1", [("PJM", 1.0)], [{"point_time": t0.isoformat(), "value": 100.0}],
        move=DataMove(20.0, 1.5, 0.0),
    )
    constraints = PlanConstraints(
        deadline_utc=t0 + timedelta(hours=9), now_utc=t0, allow_spot=False, cold_start_hours=0.5,
    )
    [candidate] = enumerate_candidates(job, constraints, [region], starts=[t0])
    rate = packaged_prices().hourly_usd(job, "us-east-1", use_spot=False)
    assert candidate.cost_usd == pytest.approx(rate * (2.0 + 0.5 + 1.5) + 20.0)


def test_spot_utility_charges_start_up_once() -> None:
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    job = JobSpec(gpu_type="H100", gpu_count=8, duration_hours=8.0)
    points = [{"point_time": t0.isoformat(), "value": 100.0}]
    regions = [
        RegionPlanInput("us-west-1", [("CAISO", 1.0)], points),
        RegionPlanInput(
            "us-east-1", [("PJM", 1.0)], points,
            move=DataMove(20.48, AssumedNetwork().hours(1024), 0.0),
        ),
    ]
    constraints = PlanConstraints(deadline_utc=t0 + timedelta(hours=12), now_utc=t0)
    spot = [c for c in enumerate_candidates(job, constraints, regions, starts=[t0]) if c.mode == JobMode.SPOT]
    cheapest = min(spot, key=lambda c: c.cost_usd)
    assert cheapest.cloud_region == "us-east-1"
    assert pick_best_candidate(spot) == cheapest


def test_the_data_move_counts_toward_deadline_cost_carbon_and_budget() -> None:
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    job = JobSpec(gpu_type="H100", gpu_count=8, duration_hours=2.0)
    points = [{"point_time": t0.isoformat(), "value": 100.0}]
    constraints = PlanConstraints(deadline_utc=t0 + timedelta(hours=6), now_utc=t0, allow_spot=False)

    def candidates(move):
        region = RegionPlanInput("us-east-1", [("PJM", 1.0)], points, move=move)
        return enumerate_candidates(job, constraints, [region], starts=[t0])

    [plain] = candidates(None)
    [moved] = candidates(DataMove(30.0, 1.0, 7.0))
    rate = packaged_prices().hourly_usd(job, "us-east-1", use_spot=False)
    assert moved.cost_usd == pytest.approx(plain.cost_usd + 30.0 + rate)
    assert moved.finish_utc == plain.finish_utc + timedelta(hours=1)
    assert moved.carbon_kg > plain.carbon_kg + 7.0
    [late] = candidates(DataMove(0.0, 10.0, 0.0))
    assert filter_by_priority([late], constraints)[0] == []
    [unknown] = candidates(DataMove(0.0, 0.0, None))
    budget = replace(constraints, carbon_budget_kg=1e9)
    assert not unknown.carbon_complete
    assert filter_by_priority([unknown], budget)[0] == []
