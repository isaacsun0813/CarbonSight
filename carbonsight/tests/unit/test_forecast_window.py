"""Ranking uses the average MOER over the whole job."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator, time_weighted_moer
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.heuristics.missing_data import NoCarbonDataError
from carbonsight_core.mapping.registry import CloudRegionEntry, Registry
from carbonsight_core.models import JobSpec
from carbonsight_core.planning import PlanConstraints, RegionPlanInput
from carbonsight_core.planning.dynamic import DynamicJob
from carbonsight_core.planning.types import JobMode
from carbonsight_core.region_ranking import AwsRegionRankingService
from conftest import flat_forecast, forecast_from


@pytest.fixture(autouse=True)
def fixed_energy(monkeypatch):
    monkeypatch.setattr(
        JobCarbonEstimator, "sample_energy_mwh",
        staticmethod(lambda job, rng=None: [job.duration_hours]),
    )


def _late(minutes):
    return datetime.now(UTC) + timedelta(minutes=minutes)


def _rank(forecasts, mappings=None, **job):
    mappings = mappings or {"us-east-1": [("A", 1.0)]}
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(
            provider="aws", region_code=code, display_name=code, wt_regions=grids,
        )
        for code, grids in mappings.items()
    }
    service = AwsRegionRankingService(
        registry, SimpleNamespace(get_forecast=lambda grid, **kwargs: forecasts[grid]),
    )
    return service.rank(
        JobSpec(gpu_type="A100", gpu_utilization=0.7, **job), RankingRequest(max_cost_premium=10.0),
    )


def _moer(ranking, job_hours):
    """Back out each region's MOER from its carbon, relative to a flat 1000 grid."""
    unit = _rank({"A": flat_forecast(1000.0)}, duration_hours=1.0).regions[0].expected_co2_kg_mean
    return {r.cloud_region: r.expected_co2_kg_mean / (unit * job_hours) * 1000 for r in ranking.regions}


def test_ranks_on_the_whole_job_not_the_first_point():
    ranking = _rank(
        {"A": forecast_from(lambda h: 100 if h < 1 else 1000), "B": flat_forecast(300.0)},
        {"us-east-1": [("A", 1.0)], "eu-north-1": [("B", 1.0)]},
        duration_hours=24.0,
    )
    assert [r.cloud_region for r in ranking.regions] == ["eu-north-1", "us-east-1"]
    assert _moer(ranking, 24) == pytest.approx({"eu-north-1": 300, "us-east-1": 962.5}, rel=1e-3)
    window = ranking.forecast_window
    assert window.end_utc - window.start_utc == timedelta(hours=24)
    assert window.extrapolated_hours == 0


@pytest.mark.parametrize("duration", [{}, {"duration_hours": 1.0}])
def test_unknown_runtime_averages_the_full_hour(duration):
    ranking = _rank({"A": forecast_from(lambda h: 100 if h < 0.5 else 300)}, **duration)
    assert _moer(ranking, 1)["us-east-1"] == pytest.approx(200, rel=1e-3)


def test_mixture_is_the_weighted_sum_of_grid_averages():
    ranking = _rank(
        {"A": forecast_from(lambda h: 100 if h < 1 else 300), "B": flat_forecast(600.0)},
        {"us-east-1": [("A", 0.25), ("B", 0.75)]},
        duration_hours=2.0,
    )
    assert _moer(ranking, 2)["us-east-1"] == pytest.approx(0.25 * 200 + 0.75 * 600, rel=1e-3)


def test_late_start_within_five_minutes_does_not_count_as_zero_carbon():
    ranking = _rank({"A": forecast_from(lambda h: 500, start=_late(4))}, duration_hours=1 / 6)
    assert _moer(ranking, 1 / 6)["us-east-1"] == pytest.approx(500, rel=1e-3)


@pytest.mark.parametrize("forecast", [
    forecast_from(lambda h: 500, start=_late(6)), forecast_from(lambda h: 500, hours=20),
])
def test_gap_over_five_minutes_is_missing_data_not_extrapolation(forecast):
    with pytest.raises(NoCarbonDataError, match="incomplete MOER coverage"):
        _rank({"A": forecast}, duration_hours=24.0)


def test_jobs_past_the_forecast_extrapolate_from_the_last_day():
    swing = forecast_from(lambda h: 600 + 300 * math.cos(2 * math.pi * h / 24))
    ranking = _rank({"A": swing}, duration_hours=120.0)
    assert _moer(ranking, 120)["us-east-1"] == pytest.approx(600, rel=1e-3)
    assert ranking.forecast_window.extrapolated_hours == 48
    assert _rank({"A": flat_forecast(600.0)}, duration_hours=72.0).forecast_window.extrapolated_hours == 0


def test_late_historical_start_is_not_undercounted():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    points = [{"point_time": (start + timedelta(minutes=4)).isoformat(), "value": 500},
              {"point_time": (start + timedelta(minutes=9)).isoformat(), "value": 500}]
    assert time_weighted_moer(points, start, start + timedelta(minutes=10)) == 500


def test_poll_ending_before_the_first_sample_keeps_monitoring():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    region = RegionPlanInput(
        cloud_region="us-east-1",
        watttime_regions=[("A", 1.0)],
        forecast_points=forecast_from(lambda h: 500, start=now + timedelta(minutes=4))["data"],
        forecast_period_seconds=300,
    )
    dyn = DynamicJob(
        JobSpec(gpu_type="A100", duration_hours=1.0),
        PlanConstraints(deadline_utc=now + timedelta(hours=8), now_utc=now),
        [region], [], simulate_preemption=False,
    )
    running = replace(dyn.make_initial_state(), mode=JobMode.ON_DEMAND, region="us-east-1")
    state = dyn.advance_work(running, 1 / 60)
    assert state.progress_hours == pytest.approx(1 / 60)
    assert state.cumulative_carbon_kg == 0
    assert not dyn.forecast_coverage_complete
