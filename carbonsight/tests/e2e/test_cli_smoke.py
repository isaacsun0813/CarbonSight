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


def test_train_script_without_watttime_fails_with_credential_error() -> None:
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
    assert result.returncode == 1, result.stderr
    assert result.stdout.strip() == ""
    assert "WATTTIME_USERNAME" in result.stderr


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
        assert "cheapest modeled immediate on-demand benchmark" in output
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


def test_stubbed_managed_run_persists_estimates_and_reports_differences(tmp_path):
    import os
    import sqlite3
    import textwrap

    import yaml
    from carbonsight_core.estimator.power_model import expected_it_power_w
    from carbonsight_core.estimator.pricing import SPOT_PRICE_FRACTION
    from carbonsight_core.models import JobSpec
    from carbonsight_core.watttime import LB_TO_KG

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "sitecustomize.py").write_text(textwrap.dedent('''\
        import json, os, socket
        from datetime import UTC, datetime, timedelta
        from pathlib import Path
        import httpx
        from carbonsight_cli.commands import run
        directory = Path(os.environ["STUB_DIRECTORY"])
        start = datetime(2026, 1, 1, tzinfo=UTC)
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                value = start + timedelta(hours=int((directory / "launch.json").exists()))
                return value.astimezone(tz) if tz else value.replace(tzinfo=None)
        run.datetime = Clock
        run.get_spot_placement_scores = lambda *args: {}
        def request(self, method, url, **kwargs):
            path = httpx.URL(url).path
            with (directory / "http.jsonl").open("a") as output:
                output.write(json.dumps({"path": path}) + "\\n")
            if str(url) == "https://api.watttime.org/v2/login":
                payload = {"token": "stub-token"}
            else:
                assert str(url).startswith("https://api.watttime.org/v3/"), url
                assert path in {"/v3/forecast", "/v3/historical"}, path
                value = 1000 if kwargs["params"]["region"] == "PJM" else 100
                first = start - timedelta(minutes=5)
                payload = {
                    "meta": {"units": "lbs_co2_per_mwh", "generated_at": first.isoformat()},
                    "data_point_period_seconds": 300,
                    "data": [{"point_time": (first + timedelta(minutes=5*i)).isoformat(), "value": value}
                             for i in range(26)],
                }
            return httpx.Response(200, json=payload, request=httpx.Request(method, url))
        def reject_network(*args, **kwargs):
            raise AssertionError("Stubbed acceptance test forbids network access")
        httpx.Client.request = request
        socket.socket.connect = reject_network
    '''))
    sky = tmp_path / "sky"
    sky.write_text(f"#!{sys.executable}\n" + textwrap.dedent('''\
        import json, os, sys
        from datetime import UTC, datetime, timedelta
        from pathlib import Path
        import yaml
        directory = Path(os.environ["STUB_DIRECTORY"])
        args = sys.argv[1:]
        with (directory / "sky.jsonl").open("a") as output:
            output.write(json.dumps(args) + "\\n")
        if args == ["--version"]:
            print("SkyPilot STUB: no AWS resources")
        elif args == ["queue", "--help"]:
            print("--output [json]")
        elif args[:2] == ["jobs", "launch"]:
            task = yaml.safe_load(Path(args[-1]).read_text())
            (directory / "launch.json").write_text(json.dumps({"args": args, "task": task}))
            print("STUBBED EXECUTION: no AWS resources created")
        elif args == ["jobs", "queue", "--all", "--refresh", "--verbose", "--output", "json"]:
            task = json.loads((directory / "launch.json").read_text())["task"]
            start = datetime(2026, 1, 1, tzinfo=UTC)
            print(json.dumps([{"job_id": 1, "status": "SUCCEEDED", "job_name": task["name"],
                "cloud": "aws", "region": "eu-north-1", "recovery_count": 0,
                "submitted_at": start.timestamp(), "start_at": start.timestamp(),
                "end_at": (start + timedelta(hours=1)).timestamp()}]))
        else:
            raise AssertionError(args)
    '''))
    sky.chmod(0o755)
    job_path = tmp_path / "job.yaml"
    job_path.write_text(yaml.safe_dump({
        "name": "stubbed-acceptance", "duration": "1h",
        "resources": {"accelerators": "T4:1"}, "run": "echo acceptance",
    }))
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"regions": [
        {"provider": "aws", "region_code": region, "wt_regions": [{"wt_region": grid, "weight": 1}]}
        for region, grid in (("us-east-1", "PJM"), ("eu-north-1", "SE"))
    ]}))
    db = tmp_path / "runs.db"
    env = {**os.environ, "STUB_DIRECTORY": str(tmp_path),
           "WATTTIME_USERNAME": "stub", "WATTTIME_PASSWORD": "stub",
           "PYTHONPATH": os.pathsep.join(map(str, (tmp_path, root / "packages/core", root / "apps/cli"))),
           "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"], "COLUMNS": "240", "NO_COLOR": "1"}

    def invoke(*args):
        result = subprocess.run(
            [sys.executable, "-m", "carbonsight_cli.main", *args], cwd=tmp_path,
            env=env, capture_output=True, text=True, timeout=30,
        )
        (tmp_path / f"{args[0]}.txt").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    output = invoke("run", str(job_path), "--registry", str(registry), "--db", str(db),
                    "--skip-preflight", "--static-pricing", "--yes")
    assert "STUBBED EXECUTION: no AWS resources created" in output
    with sqlite3.connect(db) as connection:
        connection.row_factory = sqlite3.Row
        [row] = connection.execute("SELECT * FROM runs").fetchall()
    assert row["status"] == "completed"
    assert (row["baseline_region"], row["cloud_region"], row["actual_region"]) == (
        "us-east-1", "eu-north-1", "eu-north-1",
    )
    assert row["baseline_cost_usd"] == pytest.approx(.53)
    assert row["estimated_cost_usd"] == pytest.approx(.53 * 1.15 * SPOT_PRICE_FRACTION)
    assert row["actual_duration_hours"] == 1
    assert row["actual_cost_usd"] == pytest.approx(.53 * 1.15 * SPOT_PRICE_FRACTION)
    power = expected_it_power_w(JobSpec.model_validate(json.loads(row["job_spec_json"])))
    baseline_carbon = power / 1e6 * 1000 * LB_TO_KG
    actual_carbon = power / 1e6 * 100 * LB_TO_KG
    assert row["baseline_co2_kg"] == pytest.approx(baseline_carbon)
    assert row["actual_co2_kg"] == pytest.approx(actual_carbon)
    launch = json.loads((tmp_path / "launch.json").read_text())
    assert launch["task"]["resources"]["ordered"] == [
        {"infra": "aws/eu-north-1"}, {"infra": "aws/us-east-1"},
    ]
    assert "duration" not in launch["task"] and "carbonsight" not in launch["task"]
    assert launch["task"]["name"] == f"cs-{row['run_id']}"
    assert launch["task"]["resources"]["use_spot"] is True
    assert "Auto-enabling --managed" in output
    history = invoke("history", "--db", str(db))
    report = invoke("report", "--db", str(db))
    assert "Carbon compared: 1 | Cost compared: 1" in history
    assert row["run_id"] in history and "completed" in history
    assert "CO2 (1/1 compared)" in report and "Cost (1/1 compared)" in report
    assert "Cheapest modeled immediate on-demand benchmark" in report
    assert "Estimated difference" in report and "grid forecast error" in report
    assert f"{baseline_carbon - actual_carbon:+.2f} kg" in report
    assert f"{.53 - .53 * 1.15 * SPOT_PRICE_FRACTION:+.2f} USD" in report
    requests = [json.loads(line) for line in (tmp_path / "http.jsonl").read_text().splitlines()]
    assert {request["path"] for request in requests} == {"/v2/login", "/v3/forecast", "/v3/historical"}
