"""E2E smoke: carbonsight --help and advise with fixture YAML (no live HTTP required for smoke)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_carbonsight_help() -> None:
    """Run carbonsight --help; exit 0."""
    root = Path(__file__).resolve().parents[2]
    env = {**__import__("os").environ, "PYTHONPATH": str(root / "packages" / "core") + ":" + str(root / "apps" / "cli")}
    result = subprocess.run(
        [sys.executable, "-m", "carbonsight_cli.main", "--help"],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
    )
    if result.returncode != 0:
        # Fallback: run main.py
        result = subprocess.run(
            [sys.executable, str(root / "apps" / "cli" / "carbonsight_cli" / "main.py"), "--help"],
            capture_output=True,
            text=True,
            cwd=root,
            env=env,
        )
    assert result.returncode == 0, (result.stderr or result.stdout)
    out = result.stdout or result.stderr
    assert all(command in out for command in ("advise", "plan-static", "train", "run"))


def test_plan_static_help_marks_command_experimental_and_advisory() -> None:
    """The static planner must not imply that it controls launch."""
    root = Path(__file__).resolve().parents[2]
    env = {
        **__import__("os").environ,
        "PYTHONPATH": str(root / "packages" / "core") + ":" + str(root / "apps" / "cli"),
    }
    result = subprocess.run(
        [sys.executable, "-m", "carbonsight_cli.main", "plan-static", "--help"],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
    )
    assert result.returncode == 0, (result.stderr or result.stdout)
    out = (result.stdout or result.stderr).lower()
    assert "experimental" in out
    assert "advisory" in out
    assert "never launch or wait" in out


def test_advise_parses_yaml() -> None:
    """Advise with fixture YAML; may fail on missing WattTime but must not crash on parse."""
    root = Path(__file__).resolve().parents[2]
    fixture = root / "tests" / "fixtures" / "train_minimal.yaml"
    if not fixture.exists():
        return
    cli_main = root / "apps" / "cli" / "carbonsight_cli" / "main.py"
    if not cli_main.exists():
        return
    env = {**__import__("os").environ, "PYTHONPATH": str(root / "packages" / "core") + ":" + str(root / "apps" / "cli")}
    result = subprocess.run(
        [sys.executable, str(cli_main), "advise", "--yaml", str(fixture), "--json"],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        timeout=15,
    )
    assert result.returncode == 0


def test_train_script_without_watttime_returns_empty_json() -> None:
    """train script.py builds YAML and runs advise; no creds -> []."""
    root = Path(__file__).resolve().parents[2]
    stub = root.parent / "examples" / "skypilot" / "train_stub.py"
    if not stub.is_file():
        return
    env = {**__import__("os").environ, "PYTHONPATH": str(root / "packages" / "core") + ":" + str(root / "apps" / "cli")}
    # Explicit empty values prevent python-dotenv from filling credentials from a local .env.
    env["WATTTIME_USERNAME"] = ""
    env["WATTTIME_PASSWORD"] = ""
    result = subprocess.run(
        [sys.executable, "-m", "carbonsight_cli.main", "train", str(stub), "--json"],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_history_report_dashboard_show_coverage_and_negative_savings(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from carbonsight_cli.main import app
    from carbonsight_core.estimator.carbon_model import OBSERVED_TASK_WINDOW, ObservedTotals, it_mwh
    from carbonsight_core.estimator.power_model import expected_it_power_w
    from carbonsight_core.models import JobSpec
    from carbonsight_core.region_ranking import ImmediateBaseline
    from carbonsight_core.tracking import RunLedger, RunRecord
    from carbonsight_core.watttime import LB_TO_KG
    from typer.testing import CliRunner

    monkeypatch.setenv("COLUMNS", "160")
    path = tmp_path / "runs.db"
    runner = CliRunner()

    def invoke(command):
        result = runner.invoke(app, [command, "--db", str(path)])
        assert result.exit_code == 0, result.output
        return result.output.lower()

    for command in ("history", "report", "dashboard"):
        assert "no runs recorded yet" in invoke(command)

    legacy = RunRecord(
        "old", datetime(2026, 1, 1, tzinfo=UTC), "eu-west-1", "T4", 1, 1, False,
        "us-east-1", 1, 2, 3, 4,
    )
    with RunLedger(path) as ledger:
        ledger.record(legacy)
    assert "legacy/unverified" in invoke("history")
    for command in ("report", "dashboard"):
        output = invoke(command)
        assert "0/0 compared" in output and "unavailable" in output

    with RunLedger(path) as ledger:
        start = legacy.created_utc
        job = JobSpec(gpu_type="T4", duration_hours=1)
        moer = 2 / (it_mwh(expected_it_power_w(job), 1) * LB_TO_KG)
        grid = ["PJM", 1, 3600, [{"point_time": start.isoformat(), "value": moer}], start.isoformat()]
        ledger.start("observed", job, ImmediateBaseline(
            start, region="us-east-1", instance_type="g4dn.xlarge", co2_kg=2,
            forecast_source="WattTime", forecast=json.dumps([grid]), forecast_end_utc=start + timedelta(hours=1),
        ))
        ledger.plan("observed", region="eu-west-1", use_spot=False, co2_kg=1, cost_usd=2)
        ledger.finish(
            "observed", status="completed", totals=ObservedTotals(1, 3, 3),
            duration_basis=OBSERVED_TASK_WINDOW,
            segments=[("eu-west-2", "on_demand", start, start + timedelta(hours=1))],
        )
    for command in ("report", "dashboard"):
        output = invoke(command)
        assert "immediate on-demand baseline" in output
        assert "1/1 compared" in output and "0/1 compared" in output
        assert "-1.00 kg" in output and "-50.0%" in output
    for command in ("history", "dashboard"):
        output = invoke(command)
        assert "completed" in output and "legacy/unverified" in output
        assert "eu-west-1" in output and "eu-west-2" in output and "g4dn.xlarge" in output


@pytest.mark.parametrize("forecast_issue", ["missing", "late", "partial"])
def test_history_and_report_require_declared_baseline_forecast(tmp_path, monkeypatch, forecast_issue):
    from datetime import UTC, datetime, timedelta

    from carbonsight_cli.main import app
    from carbonsight_core.estimator.carbon_model import OBSERVED_TASK_WINDOW, ObservedTotals
    from carbonsight_core.models import JobSpec
    from carbonsight_core.region_ranking import ImmediateBaseline
    from carbonsight_core.tracking import RunLedger
    from typer.testing import CliRunner

    monkeypatch.setenv("COLUMNS", "160")
    path = tmp_path / "runs.db"
    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = start + timedelta(hours=1)
    issued = start + timedelta(seconds=1) if forecast_issue == "late" else start
    sample_period = 300 if forecast_issue == "partial" else 3600
    grid = ["PJM", 1, sample_period, [{"point_time": start.isoformat(), "value": 100}], issued.isoformat()]
    with RunLedger(path) as ledger:
        ledger.start("observed", JobSpec(gpu_type="T4", duration_hours=1), ImmediateBaseline(
            start, region="us-east-1", co2_kg=123, cost_usd=2, forecast_source="WattTime",
            forecast=json.dumps([grid]) if forecast_issue != "missing" else None, forecast_end_utc=end,
        ))
        ledger.plan("observed", region="eu-west-1", use_spot=False, co2_kg=1, cost_usd=2)
        ledger.finish(
            "observed", status="completed", totals=ObservedTotals(1, 1, 1),
            duration_basis=OBSERVED_TASK_WINDOW, segments=[("eu-west-1", "on_demand", start, end)],
        )

    runner = CliRunner()
    history = runner.invoke(app, ["history", "--db", str(path)])
    assert history.exit_code == 0, history.output
    assert "123.00" not in history.output
    assert "unavailable / 2.00 USD" in history.output
    assert "Carbon compared: 0 | Cost compared: 1" in history.output
    report = runner.invoke(app, ["report", "--db", str(path)])
    assert report.exit_code == 0, report.output
    assert "0/1 compared" in report.output and "1/1 compared" in report.output
