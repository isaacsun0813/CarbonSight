"""The CLI and core against the hosted service, run in process with fake WattTime."""

import json
from types import SimpleNamespace

import httpx
import pytest
import typer
from carbonsight_api.deps import get_registry
from carbonsight_api.main import app as api_app
from carbonsight_api.refresh import ServerData
from carbonsight_cli import setup_checks
from carbonsight_cli.commands import job_setup, setup
from carbonsight_cli.main import app
from carbonsight_core import config as config_module
from carbonsight_core.config import Config
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.hosted import (
    HostedApi,
    HostedError,
    HostedRankingService,
)
from carbonsight_core.models import DataSource, JobSpec
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.watttime import WattTimeAuthError, WattTimeClient
from conftest import TEST_API_KEY, flat_forecast, grid_registry, served_forecast
from fastapi.testclient import TestClient
from typer.testing import CliRunner

MOER = {"DIRTY": 900.0, "CLEAN": 100.0, "MIDDLE": 500.0}
GRIDS = {"us-east-1": "DIRTY", "eu-north-1": "CLEAN", "us-west-2": "MIDDLE"}
SENTINEL = "cs_sentinel-key"


def _forecasts():
    return SimpleNamespace(get_forecast=lambda grid, **kwargs: flat_forecast(MOER[grid]))


@pytest.fixture
def server(monkeypatch, api_client):
    """The real API with a filled snapshot; returns the request bodies it received."""
    monkeypatch.setitem(api_app.dependency_overrides, get_registry, lambda: grid_registry(GRIDS))
    data = ServerData(grid_registry(GRIDS))
    data.refresh_forecasts(SimpleNamespace(
        check_login=lambda: None,
        get_forecast=lambda grid, **kwargs: served_forecast(MOER[grid]),
    ))
    monkeypatch.setitem(api_app.state._state, "data", data)
    sent = []

    class Recording(TestClient):
        def request(self, method, url, **kwargs):
            sent.append(kwargs.get("json"))
            return super().request(method, url, **kwargs)

    return SimpleNamespace(client=Recording(api_app), sent=sent)


def _hosted(server, registry=None) -> HostedRankingService:
    api = HostedApi("https://testserver", TEST_API_KEY, client=server.client)
    return HostedRankingService(registry or grid_registry(GRIDS), api)


def _hosted_with(api, grids) -> HostedRankingService:
    return HostedRankingService(grid_registry(grids), api)


def test_hosted_and_local_rankings_agree(server):
    job = JobSpec(gpu_type="T4", duration_hours=4)
    request = RankingRequest(max_cost_premium=5)
    local = AwsRegionRankingService(grid_registry(GRIDS), _forecasts()).rank(job, request)
    hosted = _hosted(server).rank(job, request)
    assert [r.cloud_region for r in hosted.regions] == [r.cloud_region for r in local.regions]
    assert [r.cloud_region for r in hosted.regions] == ["eu-north-1", "us-west-2", "us-east-1"]
    assert hosted.price_source == local.price_source


def test_a_short_job_is_sent_as_one_hour_and_scaled_back(server, monkeypatch):
    # Random power samples plus rounding could otherwise move the two answers apart.
    monkeypatch.setattr(JobCarbonEstimator, "sample_energy_mwh", staticmethod(lambda job, rng=None: [0.0001] * 10))
    request = RankingRequest(max_cost_premium=5)
    hour = _hosted(server).rank(JobSpec(gpu_type="T4", duration_hours=1), request)
    half = _hosted(server).rank(JobSpec(gpu_type="T4", duration_hours=0.5), request)
    assert server.sent[-1]["duration_hours"] == 1.0
    for short, full in zip(half.regions, hour.regions, strict=True):
        assert short.expected_cost_usd == pytest.approx(full.expected_cost_usd / 2)
        assert short.expected_co2_kg_mean == pytest.approx(full.expected_co2_kg_mean / 2)
        assert any("scaled" in note for note in short.notes)
    window = half.forecast_window
    assert (window.end_utc - window.start_utc).total_seconds() == 1800


def test_local_checks_decide_which_regions_are_sent_and_a_pin_works(server):
    registry = grid_registry({**GRIDS, "xx-nowhere-1": "CLEAN"})
    ranking = _hosted(server, registry).rank(JobSpec(gpu_type="T4"), RankingRequest(max_cost_premium=5))
    assert "xx-nowhere-1" not in server.sent[-1]["regions"]
    assert [(e.region, e.rule) for e in ranking.excluded] == [("xx-nowhere-1", "preflight")]

    pinned = _hosted(server).rank(JobSpec(gpu_type="T4"), RankingRequest(region_pin="us-east-1"))
    assert [r.cloud_region for r in pinned.regions] == ["us-east-1"]


def test_the_server_ranks_only_the_regions_asked_for(api_client, server):
    body = {"regions": ["us-east-1", "us-west-2"], "region_pin": "eu-north-1"}
    response = api_client.post("/v1/recommendations", json={"regions": body["regions"]})
    assert {r["cloud_region"] for r in response.json()["regions"]} <= set(body["regions"])
    # A pin outside the list ranks nothing rather than widening it.
    assert api_client.post("/v1/recommendations", json=body).status_code == 503
    assert api_client.post("/v1/recommendations", json={"regions": ["x"] * 51}).status_code == 422


@pytest.mark.parametrize("url", [
    "http://example.com", "http://localhost@example.com", "ftp://localhost", "example.com", "https://",
])
def test_an_unsafe_url_is_refused_before_any_request(url):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: pytest.fail("sent")))
    with pytest.raises(HostedError, match="https"):
        HostedApi(url, SENTINEL, client=client)


def _api(handler, url="http://127.0.0.1:8000", key=SENTINEL) -> HostedApi:
    return HostedApi(url, key, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_a_redirect_is_not_followed():
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(307, headers={"Location": "http://example.com/"})

    with pytest.raises(HostedError, match="HTTP 307"):
        _api(handler).request("GET", "/v1/ready")
    assert seen == ["127.0.0.1"]


def _raise_connect_error(request):
    raise httpx.ConnectError(f"failed with {request.headers['Authorization']}")


@pytest.mark.parametrize(("handler", "message"), [
    (lambda r: httpx.Response(401), "rejected the API key"),
    (lambda r: httpx.Response(429, headers={"Retry-After": "42"}), "in 42 seconds"),
    (lambda r: httpx.Response(503, json={"detail": f"no\ndata {SENTINEL} " + "x" * 500}), "no data"),
    (lambda r: httpx.Response(422, text="<html>"), "HTTP 422"),
    (lambda r: httpx.Response(500, text=SENTINEL), "HTTP 500"),
    (lambda r: httpx.Response(200, text="<html>"), "could not be read"),
    (_raise_connect_error, "Cannot reach"),
])
def test_errors_are_one_line_without_the_key(handler, message):
    with pytest.raises(HostedError, match=message) as err:
        _api(handler).request("GET", "/v1/ready")
    text = str(err.value)
    assert SENTINEL not in text and "\n" not in text and len(text) < 260


@pytest.mark.parametrize("key", [f"{SENTINEL}\nX-Other: 1", f"{SENTINEL}é", "x" * 500, ""])
def test_a_key_that_cannot_be_sent_is_never_echoed(key):
    with pytest.raises(HostedError) as err:
        _api(lambda r: pytest.fail("sent"), key=key)
    assert "sentinel" not in str(err.value)


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """A user with a service key and no WattTime login."""
    monkeypatch.setattr(config_module, "_load_dotenv_files", lambda: None)
    monkeypatch.setenv("CARBONSIGHT_CONFIG", str(tmp_path / "config.toml"))
    for name, value in (
        ("WATTTIME_USERNAME", ""), ("WATTTIME_PASSWORD", ""),
        ("CARBONSIGHT_API_URL", "https://testserver"), ("CARBONSIGHT_API_KEY", TEST_API_KEY),
    ):
        monkeypatch.setenv(name, value)
    job = tmp_path / "job.yaml"
    job.write_text("resources:\n  accelerators: T4:1\nduration: 2h\n")
    return job


def test_advise_uses_the_service_without_a_watttime_login(cli, server, monkeypatch):
    monkeypatch.setattr(
        job_setup, "HostedApi", lambda url, key: HostedApi(url, key, client=server.client),
    )
    monkeypatch.setattr(job_setup, "load_registry", lambda path: grid_registry(GRIDS))
    result = CliRunner().invoke(app, ["advise", "--yaml", str(cli), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["regions"][0]["cloud_region"] == "eu-north-1"


def test_a_watttime_login_wins_over_a_key():
    config = Config(watttime_username="u", watttime_password="p", api_key="k", api_url="https://x")
    service, source = job_setup.build_ranking_service(config, grid_registry(GRIDS))
    assert not isinstance(service, HostedRankingService) and isinstance(source, WattTimeClient)


def test_no_login_and_no_key_names_both(cli, monkeypatch):
    monkeypatch.setenv("CARBONSIGHT_API_KEY", "")
    result = CliRunner().invoke(app, ["advise", "--yaml", str(cli)])
    assert result.exit_code == 1
    assert "WATTTIME_USERNAME" in result.stderr and "CARBONSIGHT_API_KEY" in result.stderr


@pytest.mark.parametrize("flags", [["--max-delay", "6h"], ["--finish-by", "2099-01-01T00:00:00Z"]])
def test_deadline_flags_are_refused_before_any_call(cli, monkeypatch, flags):
    monkeypatch.setattr(job_setup, "HostedApi", lambda url, key: pytest.fail("built a client"))
    result = CliRunner().invoke(app, ["run", str(cli), "--dry-run", *flags])
    assert result.exit_code == 1, result.output
    assert "own WattTime login" in result.stderr


def test_setup_saves_and_checks_a_key_without_showing_it(cli, monkeypatch, tmp_path):
    monkeypatch.delenv("CARBONSIGHT_API_KEY")
    checked = []
    monkeypatch.setattr(setup_checks, "check_hosted", lambda api: checked.append(api))
    result = CliRunner().invoke(
        app, ["setup", "--non-interactive", "--api-key-stdin", "--json"], input=f"{SENTINEL}\n",
    )
    assert result.exit_code == 0, result.output
    again = CliRunner().invoke(app, ["setup", "--check", "--json"])
    assert json.loads(again.stdout)["ok"] and len(checked) == 2
    assert Config.from_env().api_key == SENTINEL
    for text in (result.output, again.output, repr(Config.from_env())):
        assert SENTINEL not in text


@pytest.mark.parametrize(("url", "answers", "asked_watttime"), [
    ("https://testserver", f"{SENTINEL}\n", False),
    ("https://testserver", "\nme\nsecret\n", True),
    ("", "me\nsecret\n", True),
])
def test_setup_asks_for_a_key_first_only_when_there_is_a_service(
    cli, monkeypatch, url, answers, asked_watttime,
):
    monkeypatch.delenv("CARBONSIGHT_API_KEY")
    monkeypatch.delenv("WATTTIME_USERNAME")
    monkeypatch.delenv("WATTTIME_PASSWORD")
    monkeypatch.setenv("CARBONSIGHT_API_URL", url)
    monkeypatch.setattr(setup, "_stdin_is_terminal", lambda: True)
    monkeypatch.setattr(setup_checks, "check_hosted", lambda api: None)
    monkeypatch.setattr(WattTimeClient, "check_login", lambda self: None)
    result = CliRunner().invoke(app, ["setup"], input=answers + "\n\n\n")
    assert result.exit_code == 0, result.output
    assert ("CarbonSight API key (Enter" in result.output) is bool(url)
    assert ("WattTime username" in result.output) is asked_watttime
    assert SENTINEL not in result.output


def test_nothing_is_sent_when_local_checks_leave_no_region():
    api = _api(lambda request: pytest.fail("sent"))
    ranking = _hosted_with(api, {"xx-nowhere-1": "CLEAN"}).rank(JobSpec(gpu_type="T4"), RankingRequest())
    assert ranking.regions == []
    assert [(e.region, e.rule) for e in ranking.excluded] == [("xx-nowhere-1", "preflight")]


def test_local_exclusions_are_shown_when_the_service_cannot_rank_the_rest(capsys):
    api = _api(lambda request: httpx.Response(503, json={"detail": "no data"}))
    service = _hosted_with(api, {**GRIDS, "xx-nowhere-1": "CLEAN"})
    with pytest.raises(typer.Exit):
        job_setup.rank_or_exit(service, JobSpec(gpu_type="T4"), RankingRequest(), use_spot=False)
    errors = capsys.readouterr().err
    assert "Skipping xx-nowhere-1" in errors and "no data" in errors


def test_a_region_that_was_not_sent_is_rejected(server):
    body = _hosted(server).rank(JobSpec(gpu_type="T4"), RankingRequest()).model_dump(mode="json")
    api = _api(lambda request: httpx.Response(200, json=body))
    with pytest.raises(HostedError, match="not asked for"):
        _hosted_with(api, {"ap-south-1": "CLEAN"}).rank(JobSpec(gpu_type="T4"), RankingRequest())


def _reject_login(monkeypatch):
    def check_login(self):
        raise WattTimeAuthError("rejected")

    monkeypatch.setattr(WattTimeClient, "check_login", check_login)


def test_setup_blames_a_rejected_login_and_asks_for_no_key(cli, monkeypatch):
    monkeypatch.delenv("CARBONSIGHT_API_KEY")
    monkeypatch.delenv("WATTTIME_USERNAME")
    monkeypatch.delenv("WATTTIME_PASSWORD")
    config_module.save_config({"watttime_username": "me", "watttime_password": "wrong"})
    monkeypatch.setattr(setup, "_stdin_is_terminal", lambda: True)
    _reject_login(monkeypatch)
    result = CliRunner().invoke(app, ["setup"], input="\n" * 6)
    assert "the login is what is wrong" in result.output
    assert "CarbonSight API key (Enter" not in result.output


def test_setup_says_a_key_is_unused_beside_a_login(cli, monkeypatch):
    monkeypatch.delenv("CARBONSIGHT_API_KEY")
    monkeypatch.setenv("WATTTIME_USERNAME", "me")
    monkeypatch.setenv("WATTTIME_PASSWORD", "secret")
    monkeypatch.setattr(WattTimeClient, "check_login", lambda self: None)
    result = CliRunner().invoke(
        app, ["setup", "--non-interactive", "--api-key-stdin"], input=f"{SENTINEL}\n",
    )
    assert "API key is not used or checked" in result.output


def test_data_is_sent_as_region_and_size_and_a_short_job_matches_local(server):
    job = JobSpec(
        gpu_type="T4", duration_hours=0.25,
        data=(DataSource(region="us-east-1", size_gb=10), DataSource(region="us-west-2", size_gb=None)),
    )
    request = RankingRequest(max_cost_premium=10)
    local = AwsRegionRankingService(grid_registry(GRIDS), _forecasts()).rank(job, request)
    hosted = _hosted(server).rank(job, request)
    assert server.sent[-1]["data"] == [{"region": "us-east-1", "size_gb": 40.0}]
    for mine, theirs in zip(local.regions, hosted.regions, strict=True):
        assert theirs.cloud_region == mine.cloud_region
        assert theirs.transfer_hours == pytest.approx(mine.transfer_hours)
        assert theirs.expected_cost_usd == pytest.approx(mine.expected_cost_usd)
        assert theirs.transfer_co2_kg == pytest.approx(mine.transfer_co2_kg, rel=0.05)
        # Two significant figures of the one-hour value.
        assert float(f"{theirs.transfer_co2_kg * 4:.2g}") == pytest.approx(theirs.transfer_co2_kg * 4)


@pytest.mark.parametrize("data", [
    [{"region": "us-east-1", "size_gb": 1, "bucket": "secret"}],
    [{"region": "us-east-1", "size_gb": -1}],
    [{"region": "us-east-1", "size_gb": 1}] * 21,
])
def test_the_server_refuses_bad_data(api_client, server, data):
    assert api_client.post("/v1/recommendations", json={"data": data}).status_code == 422


@pytest.mark.parametrize("explicit", [False, True])
def test_hosted_and_local_apply_the_same_spot_cost_rule(server, explicit):
    job = JobSpec(gpu_type="T4", duration_hours=4, data=(DataSource(region="us-east-1", size_gb=10),))
    request = RankingRequest(max_cost_premium=0.0, explicit_premium=explicit)
    local = AwsRegionRankingService(grid_registry(GRIDS), _forecasts()).rank(job, request, use_spot=True)
    hosted = _hosted(server).rank(job, request, use_spot=True)
    assert [r.cloud_region for r in hosted.regions] == [r.cloud_region for r in local.regions]
    assert [e.reason for e in hosted.excluded] == [e.reason for e in local.excluded]
    assert server.sent[-1]["normal_region"] == "us-east-1"
    assert ("max_cost_premium" in server.sent[-1]) is explicit


@pytest.mark.parametrize(("pin", "kept"), [
    # Far Spot cannot be called cheaper when the move there has no price.
    (None, ["us-east-1"]),
    # Nor can the pinned region's full price, so the premium rule applies instead.
    ("eu-north-1", ["eu-north-1"]),
])
def test_data_of_unknown_size_is_not_a_free_move(server, pin, kept):
    job = JobSpec(gpu_type="T4", duration_hours=4, data=(DataSource(region="us-east-1", size_gb=None),))
    request = RankingRequest(region_pin=pin)
    local = AwsRegionRankingService(grid_registry(GRIDS), _forecasts()).rank(job, request, use_spot=True)
    hosted = _hosted(server).rank(job, request, use_spot=True)
    for ranking in (local, hosted):
        assert [r.cloud_region for r in ranking.regions] == kept
        assert any(n.startswith("cost rule:") for r in ranking.regions for n in r.notes) is (pin is not None)


def test_unsized_data_is_sent_once_per_region(server):
    job = JobSpec(gpu_type="T4", data=(DataSource(region="us-east-1", size_gb=None),) * 21)
    _hosted(server).rank(job, RankingRequest(), use_spot=True)
    assert server.sent[-1]["data"] == [{"region": "us-east-1"}]
