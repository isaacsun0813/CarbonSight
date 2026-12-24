"""The hosted service: the forecast snapshot, what requests may see, and body limits."""

import asyncio
import json
import logging
import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from carbonsight_api import refresh
from carbonsight_api.deps import get_registry
from carbonsight_api.limits import MAX_BODY_BYTES
from carbonsight_api.main import app
from carbonsight_api.refresh import MAX_PRICE_AGE, ServerData, start_refreshing
from carbonsight_core.cloud.aws import live_prices
from carbonsight_core.cloud.aws.prices import LIVE_SOURCE, PUBLIC_PRICE_LIST, PriceTable
from carbonsight_core.config import Config
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator
from carbonsight_core.forecast_snapshot import ForecastSnapshot
from carbonsight_core.watttime import (
    WattTimeAuthError,
    WattTimeClient,
    WattTimeError,
)
from conftest import down_and_up_registry, served_forecast

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class WattTime:
    """Counts calls; ``down`` holds the grids that fail."""

    def __init__(self, value: float = 500.0, issued: datetime | None = None) -> None:
        self.value = value
        self.issued = issued
        self.down: set[str] = set()
        self.login_error: Exception | None = None
        self.calls = 0

    def check_login(self) -> None:
        self.calls += 1
        if self.login_error:
            raise self.login_error

    def get_forecast(self, grid, **kwargs):
        self.calls += 1
        if grid in self.down:
            raise WattTimeError(f"{grid} failed")
        return served_forecast(self.value, issued=self.issued)


@pytest.fixture
def served(monkeypatch, api_client):
    """The API over a two-grid snapshot that has not been filled yet."""
    data = ServerData(down_and_up_registry())
    monkeypatch.setitem(app.state._state, "data", data)
    monkeypatch.setitem(app.dependency_overrides, get_registry, down_and_up_registry)
    return SimpleNamespace(client=api_client, data=data)


def test_a_forecast_is_served_until_an_hour_after_it_was_issued():
    clock = Clock()
    snapshot = ForecastSnapshot(["UP"], clock=clock)
    # Fetched now, but issued 59 minutes ago.
    assert snapshot.refresh(WattTime(issued=NOW - timedelta(minutes=59))) == 0
    clock.now += timedelta(minutes=1)
    assert snapshot.get_forecast("UP")["data"]
    clock.now += timedelta(seconds=1)
    with pytest.raises(WattTimeError, match="no current forecast for UP"):
        snapshot.get_forecast("UP")
    status = snapshot.status()
    assert (status.current, status.total, status.oldest_issued) == (0, 1, NOW - timedelta(minutes=59))


@pytest.mark.parametrize("change", [
    {"meta": {"units": "lbs_co2_per_mwh"}},
    {"meta": {"units": "kg", "generated_at": NOW.isoformat()}},
    {"meta": {"units": "lbs_co2_per_mwh", "generated_at": "2026-01-01T00:00:00"}},
    {"meta": {"units": "lbs_co2_per_mwh", "generated_at": (NOW + timedelta(hours=2)).isoformat()}},
    {"data": []},
    {"data": [{"point_time": "2026-01-01T00:00:00", "value": 1}]},
    {"data": [{"point_time": NOW.isoformat(), "value": math.nan}]},
])
def test_a_forecast_that_cannot_be_dated_or_read_is_not_kept(change):
    snapshot = ForecastSnapshot(["UP"], clock=Clock())
    source = SimpleNamespace(get_forecast=lambda *a, **k: {**served_forecast(1.0, issued=NOW), **change})
    assert snapshot.refresh(source) == 1
    assert snapshot.status().current == 0


def test_a_failed_grid_keeps_its_forecast_until_it_is_too_old():
    clock, source = Clock(), WattTime(issued=NOW)
    snapshot = ForecastSnapshot(["DOWN", "UP"], clock=clock)
    snapshot.refresh(source)
    source.down, source.issued = {"DOWN"}, NOW + timedelta(minutes=45)
    clock.now += timedelta(minutes=45)
    assert snapshot.refresh(source) == 1
    assert snapshot.get_forecast("DOWN")
    clock.now += timedelta(minutes=30)
    with pytest.raises(WattTimeError):
        snapshot.get_forecast("DOWN")
    assert snapshot.get_forecast("UP")


def test_a_rejected_login_stops_the_pass():
    calls = []

    def get_forecast(grid, **kwargs):
        calls.append(grid)
        raise WattTimeAuthError("rejected")

    with pytest.raises(WattTimeAuthError):
        ForecastSnapshot(["A", "B", "C"]).refresh(SimpleNamespace(get_forecast=get_forecast))
    assert calls == ["A"]


def test_one_bad_grid_does_not_take_the_service_down(served):
    source = WattTime()
    source.down = {"DOWN"}
    served.data.refresh_forecasts(source)
    body = served.client.post("/v1/recommendations", json={}).json()
    assert [row["cloud_region"] for row in body["regions"]] == ["eu-north-1"]
    assert body["excluded"][0]["reason"] == "no current forecast for DOWN"
    ready = served.client.get("/v1/ready").json()
    assert (ready["grids_current"], ready["grids_total"]) == (1, 2)


def test_a_stale_snapshot_is_an_error_and_the_next_pass_recovers(served):
    served.data.refresh_forecasts(WattTime(issued=datetime.now(UTC) - timedelta(minutes=61)))
    assert served.client.get("/health").status_code == 200
    for response in (served.client.get("/v1/ready"), served.client.post("/v1/recommendations", json={})):
        assert response.status_code == 503, response.text
    served.data.refresh_forecasts(WattTime())
    assert served.client.get("/v1/ready").status_code == 200
    assert served.client.post("/v1/recommendations", json={}).status_code == 200


@pytest.mark.parametrize("reply", [
    served_forecast(2.0, issued=NOW - timedelta(hours=2)),
    served_forecast(2.0, issued=NOW - timedelta(minutes=20)),
    {**served_forecast(2.0, issued=NOW), "data": served_forecast(2.0, issued=NOW)["data"][:1]},
    {**served_forecast(2.0, issued=NOW), "data": served_forecast(2.0, issued=NOW)["data"][:71 * 12]},
], ids=["expired", "older-than-held", "one-sample", "an-hour-short"])
def test_a_worse_reply_does_not_replace_the_held_forecast(reply):
    snapshot = ForecastSnapshot(["UP"], clock=Clock())
    snapshot.refresh(WattTime(issued=NOW - timedelta(minutes=10)))
    held = snapshot.get_forecast("UP")

    assert snapshot.refresh(SimpleNamespace(get_forecast=lambda *a, **k: reply)) == 1

    assert snapshot.get_forecast("UP") is held


def test_setting_the_clock_back_does_not_keep_a_forecast_current():
    clock, seconds = Clock(), [0.0]
    snapshot = ForecastSnapshot(["UP"], clock=clock, monotonic=lambda: seconds[0])
    source = WattTime(issued=NOW - timedelta(minutes=30))
    snapshot.refresh(source)
    clock.now -= timedelta(minutes=20)
    seconds[0] = 29 * 60
    snapshot.refresh(source)  # the same forecast again must not restart its age
    assert snapshot.status().current == 1
    seconds[0] = 31 * 60
    assert snapshot.status().current == 0
    with pytest.raises(WattTimeError):
        snapshot.get_forecast("UP")


@pytest.mark.parametrize(("status", "max_retries", "logins", "forecasts"), [(401, 0, 2, 2), (403, 0, 1, 2)])
def test_only_a_refused_token_stops_the_pass(served, monkeypatch, caplog, status, max_retries, logins, forecasts):
    paths = []

    def answer(request):
        paths.append(request.url.path)
        if request.url.path == "/login":
            return httpx.Response(200, json={"token": "t"})
        return httpx.Response(status)

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda: client(transport=httpx.MockTransport(answer)))
    served.data.refresh_forecasts(WattTimeClient(Config(max_retries=max_retries)))

    assert (paths.count("/login"), paths.count("/v3/forecast")) == (logins, forecasts)
    assert ("WattTimeAuthError" in caplog.text) is (status == 401)


def test_a_new_token_is_tried_even_with_no_retries(monkeypatch):
    answers = [401, 200]

    def answer(request):
        if request.url.path == "/login":
            return httpx.Response(200, json={"token": "t"})
        return httpx.Response(answers.pop(0), json=served_forecast(1.0))

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda: client(transport=httpx.MockTransport(answer)))

    assert WattTimeClient(Config(max_retries=0)).get_forecast("UP")["data"]


@pytest.mark.parametrize("failure", ["grid", "login"])
def test_a_failure_is_a_warning_while_old_forecasts_last(served, caplog, failure):
    source = WattTime()
    served.data.refresh_forecasts(source)
    if failure == "grid":
        source.down = {"DOWN"}
    else:
        source.login_error = WattTimeAuthError("rejected")
    caplog.clear()

    served.data.refresh_forecasts(source)

    [record] = [r for r in caplog.records if r.name == "carbonsight_api.refresh"]
    assert record.levelno == logging.WARNING and "current=2/2" in record.getMessage()


def test_an_instance_the_live_table_lacks_is_ranked_on_packaged_prices(served, monkeypatch):
    live = PriceTable(
        source=LIVE_SOURCE, as_of=datetime.now(UTC),
        on_demand={("g4dn.xlarge", "eu-north-1"): 1.0}, spot={("g4dn.xlarge", "eu-north-1"): 0.3},
    )
    monkeypatch.setattr(refresh, "load_all_prices", lambda config, regions: (live, None))
    served.data.refresh_prices(Config())
    served.data.refresh_forecasts(WattTime())

    def rank(**job):
        response = served.client.post("/v1/recommendations", json={"use_spot": True, **job})
        assert response.status_code == 200, response.text
        return response.json()

    assert rank()["price_source"].startswith(LIVE_SOURCE)
    body = rank(gpu_type="A100-80GB", gpu_count=8)
    assert body["price_source"].startswith(PUBLIC_PRICE_LIST) and body["regions"]


def test_the_image_limits_request_headers(repo_root):
    command = (repo_root / "infra/docker/Dockerfile.api").read_text().split("CMD ")[1]
    assert '"--http", "h11", "--h11-max-incomplete-event-size", "16384"' in command


@pytest.mark.parametrize(("duration", "age_minutes", "extrapolated"), [
    (71, 0, 0), (72, 59, 1), (80, 30, 9), (720, 59, 649),
])
def test_long_jobs_rank_on_an_older_forecast(served, duration, age_minutes, extrapolated):
    served.data.refresh_forecasts(WattTime(issued=datetime.now(UTC) - timedelta(minutes=age_minutes)))
    response = served.client.post("/v1/recommendations", json={"duration_hours": duration})
    assert response.status_code == 200, response.text
    assert response.json()["forecast_window"]["extrapolated_hours"] == extrapolated


def test_requests_never_call_watttime_or_aws(served, monkeypatch):
    source = WattTime()
    served.data.refresh_forecasts(source)
    calls = source.calls
    for name in ("check_login", "get_forecast", "__init__"):
        monkeypatch.setattr(WattTimeClient, name, lambda *a, **k: pytest.fail("called WattTime"))
    monkeypatch.setattr(refresh, "load_all_prices", lambda *a: pytest.fail("called AWS"))
    monkeypatch.setattr(app.state.auth, "authorize", lambda *a: "tester")
    for _ in range(100):
        assert served.client.post("/v1/recommendations", json={}).status_code == 200
        served.client.get("/v1/ready")
    assert source.calls == calls


def test_carbon_is_coarse_and_no_response_or_log_holds_the_value_or_login(served, monkeypatch, caplog):
    energy = [0.0001 * (1 + i / 1000) for i in range(1000)]
    monkeypatch.setattr(JobCarbonEstimator, "sample_energy_mwh", staticmethod(lambda job, rng=None: energy))
    monkeypatch.setenv("WATTTIME_PASSWORD", "sentinel-password")

    def carbon(moer: float) -> list[tuple]:
        source = WattTime(moer)
        source.down = {"DOWN"}
        served.data.refresh_forecasts(source)
        response = served.client.post("/v1/recommendations", json={})
        assert str(moer) not in response.text and "sentinel" not in response.text
        return [
            (r["expected_co2_kg_mean"], r["expected_co2_kg_p10"], r["expected_co2_kg_p90"])
            for r in response.json()["regions"]
        ]

    with caplog.at_level(logging.DEBUG, logger="carbonsight_api"):
        first = carbon(876.54321)
        assert all(value == float(f"{value:.2g}") for value in first[0])
        # A nearby forecast value gives the same numbers, spread included.
        assert carbon(878.12345) == first
        for bad in (served.client.post("/v1/recommendations", json={"gpu_type": "A100"}),
                    served.client.get("/v1/ready"), served.client.get("/v1/regions")):
            assert "876.5" not in bad.text and "sentinel" not in bad.text
        source = WattTime()
        source.login_error = WattTimeAuthError("sentinel-password rejected")
        served.data.refresh_forecasts(source)
    assert "876.5" not in caplog.text and "sentinel" not in caplog.text


@pytest.mark.parametrize("error", [None, WattTimeAuthError("rejected"), WattTimeError("timed out")])
def test_a_pass_without_a_token_makes_one_call_and_says_why(served, caplog, error):
    source = None
    if error:
        source = WattTime()
        source.login_error = error
    served.data.refresh_forecasts(source)
    assert source is None or source.calls == 1
    [record] = [r for r in caplog.records if r.name == "carbonsight_api.refresh"]
    assert record.levelno == logging.ERROR
    assert "current=0/2" in record.getMessage()
    assert (type(error).__name__ if error else "no WattTime login") in record.getMessage()


def test_the_timer_waits_its_full_interval_after_a_failure(monkeypatch, caplog):
    waits, runs = [], []

    async def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            raise asyncio.CancelledError

    def job():
        runs.append(1)
        raise RuntimeError("secret detail")

    monkeypatch.setattr(refresh.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(refresh._every(900, job))
    assert (len(runs), waits) == (3, [900, 900, 900])
    assert "RuntimeError" in caplog.text and "secret detail" not in caplog.text


@pytest.mark.parametrize("login", ["", "user"])
def test_the_server_does_not_retry_watttime_and_needs_a_login_to_call_it(monkeypatch, login):
    clients, jobs = [], []
    monkeypatch.setattr(refresh, "WattTimeClient", lambda config: clients.append(config) or "client")

    async def every(seconds, job):
        jobs.append((seconds, job))

    monkeypatch.setattr(refresh, "_every", every)
    data = SimpleNamespace(refresh_forecasts=lambda client: client, refresh_prices=lambda config: None)

    async def start():
        await asyncio.gather(*start_refreshing(
            data, Config(watttime_username=login, watttime_password=login),
        ))

    asyncio.run(start())
    assert [seconds for seconds, _ in jobs] == [900, 21600]
    assert [config.max_retries for config in clients] == ([0] if login else [])


def test_live_prices_are_used_until_a_day_old(monkeypatch):
    clock = Clock()
    data = ServerData(down_and_up_registry(), clock=clock)
    live = PriceTable(source=LIVE_SOURCE, as_of=NOW, on_demand={("g4dn.xlarge", "eu-north-1"): 1.0})
    monkeypatch.setattr(refresh, "load_all_prices", lambda config, regions: (live, None))
    assert data.prices().source == PUBLIC_PRICE_LIST
    data.refresh_prices(Config())
    clock.now += MAX_PRICE_AGE
    assert data.prices() is live
    clock.now += timedelta(seconds=1)
    assert data.prices().source == PUBLIC_PRICE_LIST


def test_one_aws_error_means_packaged_prices_everywhere(monkeypatch):
    class OnDemand:
        def __init__(self, config):
            self.asked = 0

        def has_credentials(self):
            return True

        def on_demand_prices(self, instance):
            self.asked += 1
            if self.asked > 1:
                raise RuntimeError("throttled")
            return {"eu-north-1": 1.0}

    monkeypatch.setattr(live_prices, "OnDemandPriceProvider", OnDemand)
    monkeypatch.setattr(
        live_prices, "EnabledRegionsProvider",
        lambda config: SimpleNamespace(enabled_region_codes=lambda: None),
    )
    table, warning = live_prices.load_all_prices(Config(live_aws_pricing=True), ["eu-north-1"])
    assert table.source == PUBLIC_PRICE_LIST and "throttled" in warning


@pytest.mark.parametrize(("content", "headers", "status"), [
    (b" " * MAX_BODY_BYTES + b"{}", {}, 413),
    (b"{}", {"Content-Length": str(MAX_BODY_BYTES + 1)}, 413),
    (iter([b"{}"]), {}, 411),
    (b"{}", {"Transfer-Encoding": "chunked"}, 411),
])
def test_large_or_unsized_bodies_are_refused_before_the_key_check(served, content, headers, status):
    del served.client.headers["Authorization"]
    response = served.client.post("/v1/recommendations", content=content, headers=headers)
    assert response.status_code == status, response.text
    assert list(response.json()) == ["detail"]


def test_a_recommendation_body_is_well_under_the_limit():
    body = {"regions": ["ap-southeast-99"] * 50, "gpu_type": "x" * 40, "instance_type": "x" * 40}
    assert len(json.dumps(body)) < MAX_BODY_BYTES / 4
