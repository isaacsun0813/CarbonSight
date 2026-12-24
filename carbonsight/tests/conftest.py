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


def down_and_up_registry() -> Registry:
    """us-east-1 on grid DOWN, which fakes make fail, and eu-north-1 on grid UP."""
    registry = Registry()
    registry._regions = {
        ("aws", code): CloudRegionEntry(
            provider="aws", region_code=code, display_name=code, wt_regions=[(grid, 1.0)],
        )
        for code, grid in (("us-east-1", "DOWN"), ("eu-north-1", "UP"))
    }
    return registry


def pytest_configure(config: pytest.Config) -> None:
    """Block AWS credentials and live pricing for every test and subprocess; add markers."""
    os.environ["AWS_CONFIG_FILE"] = os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull
    os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
    os.environ["CARBONSIGHT_LIVE_AWS_PRICING"] = "false"
    os.environ["CARBONSIGHT_CONFIG"] = os.path.join(tempfile.mkdtemp(), "absent.toml")
    os.environ["HOME"] = os.environ["USERPROFILE"] = tempfile.mkdtemp()
    os.environ["PYTHON_DOTENV_DISABLED"] = "true"  # a developer's `.env` can hold a real login
    for name in ("CARBONSIGHT_MAX_COST_PREMIUM", "CARBONSIGHT_USE_SPOT", "CARBONSIGHT_CHECKPOINT_BUCKET"):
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


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Repo root (carbonsight/)."""
    return Path(__file__).resolve().parents[1]
