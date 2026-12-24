"""API keys and rate limits on the server."""

import json
import logging
import sys
from datetime import UTC, datetime, timedelta

import fastapi.routing
import pytest
from carbonsight_api.auth import (
    ApiKey,
    Authenticator,
    RateLimiter,
    hash_key,
    load_keys,
)
from carbonsight_api.main import app
from conftest import TEST_API_KEY
from fastapi.testclient import TestClient

UNAUTHORIZED = (401, {"detail": "Invalid or missing API key."}, "Bearer")


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def _key(key: str = TEST_API_KEY, **fields) -> ApiKey:
    return ApiKey(**{"hash": hash_key(key), "owner": "tests", "created": "2026-01-01", **fields})


def _days_from_now(days: int) -> str:
    return (datetime.now(UTC).date() + timedelta(days=days)).isoformat()


def _status(auth: Authenticator, key: str | None = TEST_API_KEY, ip: str = "10.0.0.1") -> int:
    answer = auth.authorize(None if key is None else f"Bearer {key}", ip)
    return 200 if isinstance(answer, str) else answer.status_code


def test_every_route_but_health_needs_a_key(api_client, monkeypatch):
    monkeypatch.setattr(app.router, "routes", [*app.router.routes])
    app.add_api_route("/added-later", lambda: {})
    # Newer FastAPI keeps included routers nested.
    flatten = getattr(fastapi.routing, "iter_route_contexts", lambda routes: routes)
    routes = list(flatten(app.routes))
    assert {"/health", "/v1/recommendations", "/v1/openapi.json", "/added-later"} <= {r.path for r in routes}
    anonymous = TestClient(app)
    for index, route in enumerate(routes):
        for method in route.methods:
            # A new address each time, so the failed-attempt limit does not answer instead.
            anonymous = TestClient(app, client=(f"10.0.1.{index}", 1))
            status = anonymous.request(method, route.path).status_code
            assert status == (200 if route.path == "/health" else 401), (method, route.path)


@pytest.mark.parametrize("authorization", [
    None,
    "",
    "Bearer",
    "Bearer ",
    f"Basic {TEST_API_KEY}",
    TEST_API_KEY,
    "Bearer cs_wrong",
    "Bearer cs_revoked",
    "Bearer cs_expired",
    "Bearer " + "x" * 10_000,
    b"Bearer \xff\xfe",
])
def test_every_bad_key_gets_the_same_401(monkeypatch, authorization):
    keys = [_key(), _key("cs_expired", expires=_days_from_now(0))]
    monkeypatch.setitem(app.state._state, "auth", Authenticator(keys))
    headers = {} if authorization is None else {"Authorization": authorization}
    response = TestClient(app).get("/v1/regions", headers=headers)
    assert (response.status_code, response.json(), response.headers["WWW-Authenticate"]) == UNAUTHORIZED


def test_a_key_works_until_the_day_it_expires():
    assert _status(Authenticator([_key(expires=_days_from_now(1))])) == 200


def test_the_key_is_checked_before_the_body_is_read(api_client):
    response = TestClient(app).post(
        "/v1/recommendations", content="{", headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 401


def test_the_schema_needs_a_key_and_the_docs_pages_are_off(api_client):
    assert "/v1/recommendations" in api_client.get("/v1/openapi.json").json()["paths"]
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert api_client.get(path).status_code == 404


def test_each_key_has_a_minute_and_a_day_limit():
    clock = Clock()
    auth = Authenticator([_key(per_minute=2, per_day=3), _key("cs_other", per_minute=2)], clock)
    assert [_status(auth), _status(auth)] == [200, 200]
    refused = auth.authorize(f"Bearer {TEST_API_KEY}", "10.0.0.1")
    assert (refused.status_code, refused.headers["Retry-After"]) == (429, "60")
    assert _status(auth, "cs_other") == 200

    clock.now += 60
    # The refused request did not use up the day's third.
    assert _status(auth) == 200
    refused = auth.authorize(f"Bearer {TEST_API_KEY}", "10.0.0.1")
    assert (refused.status_code, refused.headers["Retry-After"]) == (429, str(86_400 - 60))
    clock.now += 86_400
    assert _status(auth) == 200


def test_failed_attempts_are_limited_per_address():
    clock = Clock()
    auth = Authenticator([_key()], clock)
    assert [_status(auth, "cs_wrong") for _ in range(10)] == [401] * 10
    refused = auth.authorize(None, "10.0.0.1")
    assert (refused.status_code, refused.headers["Retry-After"]) == (429, "60")
    assert _status(auth) == 200
    assert _status(auth, "cs_wrong", ip="10.0.0.2") == 401
    clock.now += 60
    assert _status(auth, "cs_wrong") == 401


def test_the_limiter_forgets_the_oldest_name_when_full():
    limiter = RateLimiter(1, 60, Clock(), max_entries=3)
    for name in "abcd":
        assert limiter.retry_after(name) is None
    assert len(limiter._windows) == 3
    assert limiter.retry_after("d") == 60
    assert limiter.retry_after("a") is None


def test_no_keys_means_every_request_is_refused():
    assert load_keys("  ") == []
    assert _status(Authenticator([])) == 401


@pytest.mark.parametrize("text", [
    "SECRET",
    '[{"hash": "SECRET", "owner": "a", "created": "2026-01-01"}]',
    '[{"SECRET": 1}]',
    '{"hash": "SECRET"}',
    json.dumps([{"hash": hash_key("a"), "owner": "SECRET\nfake log line", "created": "2026-01-01"}]),
    json.dumps([{"hash": hash_key("SECRET"), "owner": "a", "created": "2026-01-01"}] * 2),
])
def test_a_bad_key_list_is_refused_without_showing_it(text):
    with pytest.raises(ValueError, match="CARBONSIGHT_API_KEYS") as err:
        load_keys(text)
    assert "SECRET" not in str(err.value)
    assert hash_key("SECRET") not in str(err.value)
    assert err.value.__suppress_context__ or err.value.__context__ is None


def test_logs_name_the_owner_and_never_the_key(caplog):
    auth = Authenticator([_key("cs_sentinel", owner="ana", per_minute=1)])
    with caplog.at_level(logging.INFO, logger="carbonsight_api"):
        _status(auth, "cs_sentinel")
        _status(auth, "cs_sentinel")
        _status(auth, "cs_sentinel-typo")
    assert "status=429 owner=ana" in caplog.text
    assert "sentinel" not in caplog.text and hash_key("cs_sentinel") not in caplog.text


def test_a_created_key_is_accepted_and_only_its_hash_is_stored(monkeypatch, capsys):
    monkeypatch.syspath_prepend("scripts")
    monkeypatch.setattr(sys, "argv", ["create_api_key.py", "--owner", "ana"])
    import create_api_key

    create_api_key.main()
    lines = capsys.readouterr().out.splitlines()
    key, entry = lines[1], lines[-1]
    assert key.startswith("cs_") and len(key) >= 46
    assert key not in entry
    assert _status(Authenticator(load_keys(f"[{entry}]")), key) == 200


def test_the_log_has_the_status_that_was_sent(api_client, caplog, monkeypatch):
    monkeypatch.setenv("WATTTIME_USERNAME", "")
    monkeypatch.setenv("WATTTIME_PASSWORD", "")
    with caplog.at_level(logging.INFO, logger="carbonsight_api"):
        assert api_client.get("/v1/ready").status_code == 503
    assert "status=503 owner=tests" in caplog.text and "status=200" not in caplog.text
