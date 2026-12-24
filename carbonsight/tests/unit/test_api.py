"""The HTTP API: status codes, error shape and request bounds."""

from types import SimpleNamespace

import pytest
from carbonsight_api.deps import get_registry
from carbonsight_api.main import app
from carbonsight_api.routes import recommendations
from carbonsight_core.mapping.registry import Registry
from carbonsight_core.watttime import WattTimeAuthError, WattTimeClient, WattTimeError
from conftest import down_and_up_registry, flat_forecast
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch, api_client) -> TestClient:
    monkeypatch.setitem(app.dependency_overrides, get_registry, down_and_up_registry)
    _set_login(monkeypatch, "user")
    return api_client


def _set_login(monkeypatch, value: str) -> None:
    # Set to empty rather than deleted, so a local .env cannot fill them back in.
    monkeypatch.setenv("WATTTIME_USERNAME", value)
    monkeypatch.setenv("WATTTIME_PASSWORD", value)


def _fake_watttime(monkeypatch, case: str) -> None:
    def get_forecast(grid, **kwargs):
        if case == "bad_login":
            raise WattTimeAuthError("rejected")
        if case == "no_data" or grid == "DOWN":
            raise WattTimeError("boom")
        return flat_forecast(100.0)

    monkeypatch.setattr(
        recommendations, "WattTimeClient", lambda config: SimpleNamespace(get_forecast=get_forecast),
    )


@pytest.mark.parametrize(("case", "status"), [
    ("ok", 200), ("no_credentials", 503), ("bad_login", 503), ("no_data", 503),
])
def test_recommendations_report_missing_data(client, monkeypatch, case, status):
    _fake_watttime(monkeypatch, case)
    if case == "no_credentials":
        _set_login(monkeypatch, "")
    response = client.post("/v1/recommendations", json={})
    assert response.status_code == status, response.text
    body = response.json()
    if case == "ok":
        assert [row["cloud_region"] for row in body["regions"]] == ["eu-north-1"]
        assert [row["region"] for row in body["excluded"]] == ["us-east-1"]
        assert body["forecast_window"]["extrapolated_hours"] == 0
    else:
        assert list(body) == ["detail"]


@pytest.mark.parametrize(("login", "ready"), [("", 503), ("rejected", 200)])
def test_only_readiness_needs_credentials_and_nothing_calls_watttime(client, monkeypatch, login, ready):
    monkeypatch.setattr(WattTimeClient, "__init__", lambda *args: pytest.fail("called WattTime"))
    _set_login(monkeypatch, login)
    assert client.get("/v1/ready").status_code == ready
    assert client.get("/v1/regions").status_code == 200
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize(("body", "field"), [
    ('{"duration_hours": 1e300}', "duration_hours"),
    ('{"duration_hours": NaN}', "duration_hours"),
    ('{"gpu_count": 1000000000000000000}', "gpu_count"),
    ('{"gpu_count": -5}', "gpu_count"),
    ('{"max_cost_premium": -9}', "max_cost_premium"),
    ('{"gpu_type": "' + "x" * 5_000_000 + '"}', "gpu_type"),
    ('{"surprise": "secret-value"}', "surprise"),
    ('{"' + "x" * 1000 + '": 1}', "body"),
    ('{"gpu_count": ', "body"),
    ('{"gpu_type": "secret-value\\nx"}', "gpu_type"),
])
def test_bad_input_gets_a_short_422_without_the_input(client, body, field):
    response = client.post(
        "/v1/recommendations", content=body, headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail.startswith(f"{field}: ")
    assert len(detail) < 300
    for submitted in ("1e+300", "1000000000000000000", "-5", "-9", "xxxxxxxx", "secret-value"):
        assert submitted not in detail


@pytest.mark.parametrize(("body", "expected"), [
    ({"gpu_type": "A100"}, "A100:8"),
    ({"gpu_type": "unknown", "gpu_power_limit_w": 72}, "Supported GPUs"),
])
def test_a_shape_aws_does_not_sell_is_rejected(client, body, expected):
    response = client.post("/v1/recommendations", json=body)
    assert response.status_code == 422
    assert expected in response.json()["detail"]


def test_an_empty_ranking_is_an_error(client, monkeypatch):
    _fake_watttime(monkeypatch, "ok")
    monkeypatch.setitem(app.dependency_overrides, get_registry, Registry)
    response = client.post("/v1/recommendations", json={})
    assert response.status_code == 503
    assert response.json()["detail"]


def test_an_unexpected_error_has_the_same_shape(client, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_registry, lambda: 1 / 0)
    response = TestClient(app, raise_server_exceptions=False, headers=client.headers).get("/v1/regions")
    assert (response.status_code, response.json()) == (500, {"detail": "Internal server error."})


@pytest.mark.parametrize(("method", "path"), [
    ("post", "/v1/runs"), ("get", "/v1/runs/abc"), ("post", "/v1/mappings/revalidate"),
])
def test_removed_routes_are_gone(client, method, path):
    assert client.request(method, path).status_code == 404
