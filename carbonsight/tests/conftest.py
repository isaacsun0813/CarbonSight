"""Pytest config; load dotenv for E2E if present."""
import os
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from carbonsight_core.mapping.registry import CloudRegionEntry, Registry


def forecast_from(
    value_at_hour: Callable[[float], float], *, hours: float = 72, start: datetime | None = None,
) -> dict:
    """A 5-minute WattTime forecast, beginning now unless ``start`` is given."""
    start = start or datetime.now(UTC)
    return {"data": [
        {"point_time": (start + timedelta(minutes=5 * i)).isoformat(), "value": value_at_hour(i / 12)}
        for i in range(int(hours * 12))
    ]}


def flat_forecast(value: float, *, hours: float = 72) -> dict:
    """A constant forecast beginning now."""
    return forecast_from(lambda _: value, hours=hours)


def served_forecast(value: float, *, issued: datetime | None = None) -> dict:
    """A forecast as WattTime sends it, with the issue time and units a snapshot needs."""
    issued = issued or datetime.now(UTC)
    return {
        **forecast_from(lambda _: value, start=issued),
        "meta": {"generated_at": issued.isoformat(), "units": "lbs_co2_per_mwh"},
    }


def grid_registry(grids: dict[str, str]) -> Registry:
    """A registry of AWS regions, each on the one grid ``grids`` names."""
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(
            provider="aws", region_code=code, display_name=code, wt_regions=[(grid, 1.0)],
        )
        for code, grid in grids.items()
    }
    return registry


def down_and_up_registry() -> Registry:
    """us-east-1 on grid DOWN, which fakes make fail, and eu-north-1 on grid UP."""
    return grid_registry({"us-east-1": "DOWN", "eu-north-1": "UP"})


def pytest_configure(config: pytest.Config) -> None:
    """Block AWS credentials and live pricing for every test and subprocess; add markers."""
    os.environ["AWS_CONFIG_FILE"] = os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull
    os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
    os.environ["CARBONSIGHT_LIVE_AWS_PRICING"] = "false"
    os.environ["CARBONSIGHT_CONFIG"] = os.path.join(tempfile.mkdtemp(), "absent.toml")
    os.environ["HOME"] = os.environ["USERPROFILE"] = tempfile.mkdtemp()
    os.environ["PYTHON_DOTENV_DISABLED"] = "true"  # a developer's `.env` can hold a real login
    for name in ("CARBONSIGHT_MAX_COST_PREMIUM", "CARBONSIGHT_USE_SPOT", "CARBONSIGHT_CHECKPOINT_BUCKET",
                 "CARBONSIGHT_API_KEY", "CARBONSIGHT_API_URL", "CARBONSIGHT_API_KEYS"):
        os.environ.pop(name, None)
    for name in (
        "AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
        "AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    ):
        os.environ.pop(name, None)
    config.addinivalue_line("markers", "e2e: end-to-end tests (may use vcr replay)")
    config.addinivalue_line(
        "markers",
        "integration: needs live credentials or external services (skipped in default CI)",
    )


TEST_API_KEY = "cs_test-key"


@pytest.fixture
def api_client(monkeypatch):
    """The API with one accepted key, sent by default."""
    from carbonsight_api.auth import ApiKey, Authenticator, hash_key
    from carbonsight_api.main import app
    from fastapi.testclient import TestClient

    key = ApiKey(hash=hash_key(TEST_API_KEY), owner="tests", created="2026-01-01")
    monkeypatch.setitem(app.state._state, "auth", Authenticator([key]))  # State has no __dict__ entry
    return TestClient(app, headers={"Authorization": f"Bearer {TEST_API_KEY}"})


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Repo root (carbonsight/)."""
    return Path(__file__).resolve().parents[1]
