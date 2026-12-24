"""Run `advise` against an installed wheel with WattTime stubbed and the network blocked."""

import json
import os
import socket
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import carbonsight_core
from carbonsight_cli.main import app
from carbonsight_core.watttime import WattTimeClient
from typer.testing import CliRunner


def _no_network(*args, **kwargs):
    raise AssertionError("network access attempted")


def _flat_forecast(self, region, **kwargs):
    now = datetime.now(UTC)
    return {"data": [
        {"point_time": (now + timedelta(minutes=5 * i)).isoformat(), "value": 500.0}
        for i in range(72 * 12)
    ]}


def main() -> None:
    checkout = Path(__file__).resolve().parents[2]
    imported = Path(carbonsight_core.__file__).resolve()
    assert not imported.is_relative_to(checkout / "packages"), f"not the installed wheel: {imported}"

    socket.socket.connect = _no_network
    WattTimeClient.get_forecast = _flat_forecast
    os.environ["CARBONSIGHT_CONFIG"] = os.devnull
    os.environ["WATTTIME_USERNAME"] = os.environ["WATTTIME_PASSWORD"] = "stub"

    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "job.yaml"
        job.write_text("resources:\n  accelerators: T4:1\nduration: 1h\n")
        result = CliRunner().invoke(app, ["advise", "--yaml", str(job), "--static-pricing", "--json"])

    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    regions = json.loads(result.stdout)["regions"]
    assert regions, "advise returned no regions"
    print(f"advise ranked {len(regions)} regions")


if __name__ == "__main__":
    main()
