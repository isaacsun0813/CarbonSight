"""Ranking rules, and the service and API paths that apply them."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from carbonsight_cli.main import app
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.heuristics.cost_ceiling import CostCeilingPolicy
from carbonsight_core.heuristics.long_jobs import LastDayExtrapolation
from carbonsight_core.heuristics.missing_data import MissingDataPolicy, NoCarbonDataError
from carbonsight_core.mapping.registry import CloudRegionEntry, Registry
from carbonsight_core.models import EstimateResult, JobSpec
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.watttime import WattTimeAuthError, WattTimeError
from conftest import flat_forecast
from typer.testing import CliRunner


def _row(region: str, co2: float | None, cost: float = 10.0) -> EstimateResult:
    return EstimateResult(
        cloud="aws", cloud_region=region, watttime_regions=[("GRID", 1.0)],
        expected_cost_usd=cost, expected_co2_kg_mean=co2, mapping_confidence=1.0,
        carbon_missing_reason=None if co2 is not None else f"{region} failed",
    )


@pytest.mark.parametrize(("request_", "kept"), [
    (RankingRequest(), ["a"]),
    (RankingRequest(region_pin="b"), ["a", "b"]),
    (RankingRequest(region_pin="b", carbon_budget_kg=1.0), ["a"]),
])
def test_missing_data_is_dropped_unless_pinned_without_a_budget(request_, kept):
    rows, excluded = MissingDataPolicy().apply([_row("a", 1.0), _row("b", None)], request_)
    assert [row.cloud_region for row in rows] == kept
    assert [e.region for e in excluded] == [r for r in ["a", "b"] if r not in kept]


def test_no_carbon_data_anywhere_is_an_error():
    with pytest.raises(NoCarbonDataError, match=r"2 region\(s\): a failed"):
        MissingDataPolicy().apply([_row("a", None), _row("b", None)], RankingRequest())


@pytest.mark.parametrize(("premium", "kept"), [(0.2, ["green", "cheap"]), (-0.5, ["pricey"])])
def test_cost_ceiling_ranks_greenest_and_never_empties(premium, kept):
    rows = [_row("cheap", 3.0, 10), _row("pricey", 1.0, 20), _row("green", 2.0, 11)]
    visible, excluded = CostCeilingPolicy().apply(rows, RankingRequest(max_cost_premium=premium))
    assert [row.cloud_region for row in visible] == kept
    assert len(visible) + len(excluded) == 3


def _registry() -> Registry:
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(
            provider="aws", region_code=code, display_name=code, wt_regions=[(grid, 1.0)],
        )
        for code, grid in (("us-east-1", "DOWN"), ("eu-north-1", "UP"))
    }
    return registry


def _forecast(failure: type[Exception] | None):
    def get_forecast(grid, **kwargs):
        if failure is not None and (failure is WattTimeAuthError or grid == "DOWN"):
            raise failure("boom")
        return flat_forecast(5000.0)

    return get_forecast


def test_failed_region_is_excluded_and_cannot_outrank_a_real_one():
    service = AwsRegionRankingService(_registry(), SimpleNamespace(get_forecast=_forecast(WattTimeError)))
    ranking = service.rank(JobSpec(gpu_type="A100"), RankingRequest(max_cost_premium=1.0))
    assert [row.cloud_region for row in ranking.regions] == ["eu-north-1"]
    assert [(e.region, e.rule, e.reason) for e in ranking.excluded] == [("us-east-1", "missing_data", "boom")]


def test_bad_login_stops_after_one_attempt():
    calls = []

    def get_forecast(grid, **kwargs):
        calls.append(grid)
        raise WattTimeAuthError("rejected")

    service = AwsRegionRankingService(_registry(), SimpleNamespace(get_forecast=get_forecast))
    with pytest.raises(WattTimeAuthError):
        service.rank(JobSpec(gpu_type="A100"), RankingRequest())
    assert len(calls) == 1


@pytest.mark.parametrize(("case", "status"), [
    ("ok", 200), ("no_registry", 503), ("no_credentials", 503), ("bad_login", 503), ("no_data", 503),
])
def test_api_reports_missing_data(monkeypatch, tmp_path, case, status):
    from carbonsight_api.main import app
    from carbonsight_api.routes import recommendations
    from fastapi.testclient import TestClient

    path = tmp_path / "registry.json"
    path.write_text("{}")
    monkeypatch.setattr(app.state, "registry_path", None if case == "no_registry" else path, raising=False)
    monkeypatch.setattr(recommendations, "Registry", _registry)
    monkeypatch.setattr(Registry, "load_json", lambda *a: None)
    monkeypatch.setattr(recommendations, "configure_pricing", lambda config: None)
    user = "" if case == "no_credentials" else "user"
    monkeypatch.setattr(
        recommendations.Config, "from_env",
        classmethod(lambda cls: SimpleNamespace(watttime_username=user, watttime_password="pass")),
    )

    def get_forecast(grid, **kwargs):
        if case == "bad_login":
            raise WattTimeAuthError("rejected")
        if case == "no_data" or grid == "DOWN":
            raise WattTimeError("boom")
        return flat_forecast(100.0)

    monkeypatch.setattr(recommendations, "WattTimeClient", lambda config: SimpleNamespace(get_forecast=get_forecast))
    response = TestClient(app).post("/v1/recommendations", json={})
    assert response.status_code == status, response.text
    if case == "ok":
        body = response.json()
        assert [row["cloud_region"] for row in body["regions"]] == ["eu-north-1"]
        assert [row["region"] for row in body["excluded"]] == ["us-east-1"]
        assert body["forecast_window"]["extrapolated_hours"] == 0


def test_long_jobs_reuse_the_last_day_of_the_forecast():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = start + timedelta(hours=72)
    assert LastDayExtrapolation().reference_window(start, end) == (end - timedelta(hours=24), end)


@pytest.mark.parametrize("command", ["advise", "run", "train", "plan-static"])
def test_cli_rejects_a_negative_cost_premium(command):
    result = CliRunner().invoke(app, [command, "--max-cost-premium", "-0.5"])
    assert result.exit_code == 2
    assert "max-cost-premium" in result.output
