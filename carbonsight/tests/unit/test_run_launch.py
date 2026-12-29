"""Exercise the launch workflow with fake providers and a temporary run ledger."""

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
import yaml
from carbonsight_cli.commands import job_setup
from carbonsight_cli.commands import run as run_mod
from carbonsight_cli.main import app
from carbonsight_core.cloud.aws.prices import packaged_prices
from carbonsight_core.mapping.registry import CloudRegionEntry, Registry
from carbonsight_core.models import EstimateResult
from carbonsight_core.region_ranking import IMMEDIATE_BASELINE_POLICY
from carbonsight_core.tracking import RunLedger
from carbonsight_core.watttime import WattTimeAuthError, WattTimeError
from conftest import flat_forecast
from typer.testing import CliRunner

JOB_YAML = {
    "name": "char-job",
    "resources": {"accelerators": "T4:1"},
    "duration": "1h",
    "run": "python train.py\n",
}


@dataclass
class FakeConfig:
    watttime_username: str = "user"
    watttime_password: str = "pass"
    api_key: str = ""
    api_url: str = ""
    live_aws_pricing: bool = False
    checkpoint_bucket: str | None = "my-ckpts"
    max_cost_premium: float = 0.20
    max_cost_premium_set: bool = False
    use_spot: bool | None = None

    @property
    def has_watttime_login(self) -> bool:
        return bool(self.watttime_username and self.watttime_password)


def _runs(yaml_path: Path):
    path = yaml_path.parent / "runs.db"
    if not path.exists():
        return []
    with RunLedger(path) as ledger:
        return ledger.all()


def _t4(region: str) -> float:
    return packaged_prices().hourly_usd(run_mod.JobSpec(gpu_type="T4"), region, use_spot=False)


def _estimate() -> EstimateResult:
    return EstimateResult(
        cloud="aws",
        cloud_region="eu-north-1",
        watttime_regions=[("SE", 1.0)],
        expected_cost_usd=10.0,
        expected_co2_kg_mean=1.0,
        expected_co2_kg_p10=0.8,
        expected_co2_kg_p90=1.2,
        mapping_confidence=1.0,
    )


@pytest.fixture
def harness(tmp_path: Path, monkeypatch):
    calls: dict = {"launches": []}
    now = datetime(2026, 1, 1, tzinfo=UTC)

    class LaunchDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

    monkeypatch.setattr(run_mod, "datetime", LaunchDatetime)

    yaml_path = tmp_path / "job.yaml"
    yaml_path.write_text(yaml.dump(JOB_YAML, sort_keys=False))
    registry_path = tmp_path / "registry.json"
    registry_path.write_text("{}")

    class FakeRegistry(Registry):
        def load_json(self, path) -> None:
            calls["registry_path"] = path
            self._regions = {
                ("aws", code): CloudRegionEntry(
                    provider="aws", region_code=code, display_name=code,
                    wt_regions=[(grid, 1.0)] if grid else [],
                )
                for code, grid in (("eu-north-1", "SE"), ("us-east-1", None), ("us-west-2", "PACW"))
            }

    class FakeEstimator:
        def __init__(self, watt_time, *, prices):
            pass

        def observed_totals(self, *args):
            return run_mod.ObservedTotals(duration_hours=1, co2_kg=0.9, cost_usd=9.0)

    def fake_launch(patched, **kwargs):
        nonlocal now
        calls["launches"].append((patched, kwargs))
        calls["task_start"] = now
        now += timedelta(hours=1)
        return 0

    monkeypatch.setattr(job_setup, "S3DataReader", lambda config: SimpleNamespace(
        bucket_region=lambda bucket: "eu-north-1",
        size_gb=lambda bucket, prefix, region: calls.setdefault("sized", []).append((bucket, prefix)),
    ))
    monkeypatch.setattr(job_setup, "Registry", FakeRegistry)
    monkeypatch.setattr(job_setup, "DEFAULT_REGISTRY_PATH", registry_path)
    monkeypatch.setattr(
        job_setup.Config, "from_env", classmethod(lambda cls: FakeConfig())
    )
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: SimpleNamespace(get_forecast=lambda *a, **k: {}))
    def collect(self, job, **kwargs):
        rows = _runs(yaml_path)
        if rows:
            [run] = [row for row in rows if row.status == "planning"]
            assert run.baseline_policy == IMMEDIATE_BASELINE_POLICY
            assert run.cloud_region is None
            calls["decision"] = run
        return [] if kwargs.get("region_pin") not in (None, "eu-north-1") else [_estimate()]

    calls["collect_estimates"] = run_mod.AwsRegionRankingService.collect_estimates
    monkeypatch.setattr(run_mod.AwsRegionRankingService, "collect_estimates", collect)
    # The fake estimate's cost is not comparable with real prices.
    monkeypatch.setattr(run_mod.AwsRegionRankingService, "_normal_on_demand_usd", lambda *a: 50.0)
    monkeypatch.setattr(run_mod, "launch_skypilot_with_patched_yaml", fake_launch)
    monkeypatch.setattr(run_mod, "JobCarbonEstimator", FakeEstimator)
    monkeypatch.setattr(run_mod, "_require_sky_cli", lambda: None)
    monkeypatch.setattr(run_mod, "_require_sky_observations", lambda: None)
    def sky(cmd, **kwargs):
        if cmd[1] in {"status", "down"}:
            return SimpleNamespace(returncode=0, stdout="[]")
        if cmd[1] == "jobs":
            start = calls["task_start"]
            return SimpleNamespace(returncode=0, stdout=json.dumps([{
                "job_name": yaml.safe_load(calls["launches"][-1][0])["name"], "job_id": 1, "status": "SUCCEEDED",
                "cloud": "aws", "region": calls.get("job_region", "eu-north-1"), "recovery_count": 0,
                "submitted_at": start.timestamp(), "start_at": start.timestamp(),
                "end_at": (start + timedelta(hours=1)).timestamp(),
            }]))
        assert cmd[:4] == ["sky", "queue", "--output", "json"]
        start = calls["task_start"]
        return SimpleNamespace(returncode=0, stdout=json.dumps({cmd[-1]: [{
            "job_id": 1, "status": "SUCCEEDED", "submitted_at": start.timestamp(), "start_at": start.timestamp(),
            "end_at": (start + timedelta(hours=1)).timestamp(),
        }]}))

    monkeypatch.setattr(run_mod.subprocess, "run", sky)
    return yaml_path, calls


def _run(yaml_path: Path, **overrides):
    kwargs = {
        "skip_preflight": True,
        "db_path": yaml_path.parent / "runs.db",
    }
    kwargs.update(overrides)
    return run_mod.run_launch(yaml_path, run_mod.LaunchOptions(**kwargs))


@pytest.mark.parametrize("option, message", [
    ("dry_run", "Patched YAML for SkyPilot (dry run)"),
    ("no_exec", "Skipping launch (--no-exec)"),
])
def test_preview_prints_yaml_without_launch_or_run(harness, capsys, option, message) -> None:
    yaml_path, calls = harness
    _run(yaml_path, checkpoint=True, **{option: True})
    output = capsys.readouterr()
    assert message in output.out
    assert "Continue later" not in output.err
    assert calls["launches"] == []
    assert not _runs(yaml_path)


@pytest.mark.parametrize("forecast_timeout", [False, True])
def test_persisted_plan_requires_forecast_carbon(harness, monkeypatch, capsys, forecast_timeout):
    yaml_path, calls = harness
    # Only a pinned region may launch without a forecast.
    resources = {**JOB_YAML["resources"], "infra": "aws/eu-north-1"}
    yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "resources": resources}))

    def forecast(*args, **kwargs):
        if forecast_timeout:
            raise WattTimeError("forecast timed out")
        return flat_forecast(100)

    monkeypatch.setattr(run_mod.AwsRegionRankingService, "collect_estimates", calls["collect_estimates"])
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: SimpleNamespace(get_forecast=forecast))
    _run(yaml_path, use_spot=False)

    [run] = _runs(yaml_path)
    assert run.status == "completed"
    assert run.estimated_cost_usd > 0
    assert (run.estimated_co2_kg is None) is forecast_timeout
    output = capsys.readouterr().out
    assert ("IT CO2 mean (ranking)=unknown" in output) is forecast_timeout
    if not forecast_timeout:
        assert f"IT CO2 mean (ranking)={run.estimated_co2_kg:.2f}kg" in output


@pytest.mark.parametrize("case", ["bad_login", "no_data", "budget", "deadline"])
def test_launch_refuses_without_carbon_data(harness, monkeypatch, capsys, case):
    yaml_path, calls = harness
    overrides = {"dry_run": True}
    if case in ("budget", "deadline"):
        resources = {**JOB_YAML["resources"], "infra": "aws/eu-north-1"}
        yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "resources": resources}))
    if case == "budget":
        overrides["carbon_budget_kg"] = 10.0
    if case == "deadline":
        overrides["finish_by"] = datetime(2030, 1, 1, tzinfo=UTC)

    def forecast(*args, **kwargs):
        if case == "bad_login":
            raise WattTimeAuthError("WattTime rejected the login.")
        raise WattTimeError("forecast timed out")

    monkeypatch.setattr(run_mod.AwsRegionRankingService, "collect_estimates", calls["collect_estimates"])
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: SimpleNamespace(get_forecast=forecast))
    with pytest.raises(typer.Exit) as excinfo:
        _run(yaml_path, use_spot=False, **overrides)

    assert excinfo.value.exit_code == 1
    *_, line = capsys.readouterr().err.strip().splitlines()
    assert line.startswith("Error: ")
    assert calls["launches"] == []


@pytest.mark.parametrize("preview", [False, True])
def test_static_spot_orders_only_affordable_regions(harness, monkeypatch, capsys, preview) -> None:
    yaml_path, calls = harness
    resources = {"accelerators": "T4:1", "instance_type": "g4dn.xlarge", "disk_size": 50}
    yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "resources": resources}))
    estimates = [
        _estimate().model_copy(update={
            "cloud_region": f"region-{index}",
            "expected_co2_kg_mean": float(max(1, index)),
            "expected_cost_usd": 100.0 if index == 2 else 10.0,
        })
        for index in range(8)
    ]
    monkeypatch.setattr(
        run_mod.AwsRegionRankingService, "collect_estimates", lambda *a, **k: estimates
    )
    score_calls = []

    def placement_scores(instance_type, nodes, regions):
        score_calls.append((instance_type, nodes, regions))
        return {"region-1": 9}

    monkeypatch.setattr(run_mod, "get_spot_placement_scores", placement_scores)
    calls["job_region"] = "-"
    _run(yaml_path, dry_run=preview)
    captured = capsys.readouterr()
    if preview:
        assert score_calls == []
        assert calls["launches"] == []
        patched = captured.out.split("--- Patched YAML for SkyPilot (dry run) ---\n")[1]
    else:
        assert score_calls[0][:2] == ("g4dn.xlarge", 1)
        assert len(calls["launches"]) == 1
        patched = calls["launches"][0][0]
        assert "SkyPilot launch region is unknown" in captured.err
        assert "Actual IT CO₂ estimate: unavailable" in captured.out

    initial = ["region-0", "region-1"] if preview else ["region-1", "region-0"]
    if preview:
        assert not _runs(yaml_path)
    else:
        assert _runs(yaml_path)[0].cloud_region == initial[0]
    assert yaml.safe_load(patched)["resources"] == {
        **resources,
        "use_spot": True,
        "ordered": [{"infra": f"aws/{region}"} for region in [*initial, "region-3", "region-4", "region-5"]],
    }


def test_static_no_spot_disables_spot_in_yaml(harness) -> None:
    yaml_path, calls = harness
    resources = {**JOB_YAML["resources"], "use_spot": True}
    yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "resources": resources}))
    _run(yaml_path, use_spot=False)
    assert yaml.safe_load(calls["launches"][0][0])["resources"] == {
        **resources, "use_spot": False, "infra": "aws/eu-north-1",
    }


@pytest.mark.parametrize("location", [{"infra": "aws/us-east-1"}, {"region": "us-east-1"}])
def test_explicit_aws_region_pins_ordinary_launch(harness, monkeypatch, location) -> None:
    yaml_path, calls = harness
    resources = {**JOB_YAML["resources"], **location}
    yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "resources": resources}))
    pinned = _estimate().model_copy(update={"cloud_region": "us-east-1", "expected_co2_kg_mean": 4.0})
    monkeypatch.setattr(
        run_mod.AwsRegionRankingService, "collect_estimates", lambda *a, **k: [pinned] if k["region_pin"] == "us-east-1" else [_estimate(), pinned]
    )

    _run(yaml_path)

    assert yaml.safe_load(calls["launches"][0][0])["resources"] == {
        "accelerators": "T4:1", "infra": "aws/us-east-1", "use_spot": True,
    }
    assert _runs(yaml_path)[0].cloud_region == "us-east-1"


def test_explicit_aws_region_limits_deadline_plan(harness, monkeypatch) -> None:
    yaml_path, calls = harness
    resources = {**JOB_YAML["resources"], "infra": "aws/eu-north-1"}
    yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "resources": resources}))
    other = _estimate().model_copy(update={"cloud_region": "us-east-1"})
    monkeypatch.setattr(
        run_mod.AwsRegionRankingService, "collect_estimates", lambda *a, **k: [_estimate()] if k["region_pin"] == "eu-north-1" else [other, _estimate()]
    )

    def check_plan_inputs(reg, watt_time, job, estimates, **kwargs):
        assert [row.cloud_region for row in estimates] == ["eu-north-1"]
        raise typer.Exit(9)

    monkeypatch.setattr(run_mod, "_build_dynamic_plan_inputs", check_plan_inputs)
    with pytest.raises(typer.Exit) as exc:
        _run(yaml_path, finish_by=run_mod.datetime(2030, 1, 1, tzinfo=run_mod.UTC))
    assert exc.value.exit_code == 9
    assert calls["launches"] == []


@pytest.mark.parametrize(
    ("location", "error"),
    [
        ({"infra": "aws/us-east-1"}, "No eligible estimate for the pinned AWS region"),
        ({"infra": "aws/us-east-1/us-east-1a"}, "availability-zone pin"),
        ({"region": "us-east-1", "zone": "us-east-1a"}, "availability-zone pin"),
        ({"ordered": [{"infra": "aws/us-east-1"}]}, "without ordered or any_of"),
        ({"any_of": [{"infra": "aws/us-east-1"}]}, "without ordered or any_of"),
    ],
)
def test_unsupported_or_unavailable_location_fails_closed(harness, capsys, location, error) -> None:
    yaml_path, calls = harness
    resources = {**JOB_YAML["resources"], **location}
    yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "resources": resources}))

    with pytest.raises(typer.Exit) as exc:
        _run(yaml_path)
    assert exc.value.exit_code == 1
    assert error in capsys.readouterr().err
    assert calls["launches"] == []


def test_validate_sky_raises_exit_zero_on_success(harness) -> None:
    yaml_path, calls = harness
    with pytest.raises(typer.Exit) as excinfo:
        _run(yaml_path, validate_sky=True)
    assert excinfo.value.exit_code == 0
    assert len(calls["launches"]) == 1
    assert calls["launches"][0][1]["dryrun"] is True
    assert not _runs(yaml_path)


def test_zero_poll_seconds_exits(harness) -> None:
    yaml_path, _calls = harness
    with pytest.raises(typer.Exit) as excinfo:
        _run(yaml_path, poll_seconds=0)
    assert excinfo.value.exit_code == 1


def test_bad_max_delay_exits_before_any_watttime_call(harness, monkeypatch, capsys) -> None:
    yaml_path, _calls = harness
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: pytest.fail("WattTime was used"))
    with pytest.raises(typer.Exit) as excinfo:
        _run(yaml_path, max_delay="bogus")
    assert excinfo.value.exit_code == 1
    assert "Invalid duration 'bogus'" in capsys.readouterr().err


def test_empty_estimates_exits(harness, monkeypatch) -> None:
    yaml_path, _calls = harness
    monkeypatch.setattr(
        run_mod.AwsRegionRankingService,
        "collect_estimates",
        lambda self, job, **kwargs: [],
    )
    with pytest.raises(typer.Exit) as excinfo:
        _run(yaml_path)
    assert excinfo.value.exit_code == 1
    [run] = _runs(yaml_path)
    assert run.status == "failed" and run.baseline_region == "us-east-1"


def test_missing_credentials_exits(harness, monkeypatch) -> None:
    yaml_path, _calls = harness
    monkeypatch.setattr(
        job_setup.Config,
        "from_env",
        classmethod(lambda cls: FakeConfig(watttime_username="", watttime_password="")),
    )
    with pytest.raises(typer.Exit) as excinfo:
        _run(yaml_path)
    assert excinfo.value.exit_code == 1


def test_deadline_without_runtime_fails_before_aws_calls(harness, monkeypatch) -> None:
    from datetime import UTC, datetime

    yaml_path, calls = harness
    data = dict(JOB_YAML)
    del data["duration"]
    yaml_path.write_text(yaml.safe_dump(data))

    def unexpected(*args, **kwargs):
        pytest.fail("Deadline must be validated before collecting estimates")

    monkeypatch.setattr(run_mod.AwsRegionRankingService, "collect_estimates", unexpected)
    with pytest.raises(typer.Exit) as excinfo:
        _run(yaml_path, finish_by=datetime(2030, 1, 1, tzinfo=UTC))
    assert excinfo.value.exit_code == 1
    assert calls["launches"] == []


@pytest.mark.parametrize("command", ["run", "train"])
@pytest.mark.parametrize("flags, expected", [([], False), (["--probe"], True)])
def test_probe_cli_requires_opt_in(tmp_path, monkeypatch, command, flags, expected) -> None:
    from carbonsight_cli.commands import train as train_mod
    from carbonsight_cli.main import app
    from typer.testing import CliRunner

    path = tmp_path / ("job.yaml" if command == "run" else "train.py")
    path.touch()
    options = []
    module = run_mod if command == "run" else train_mod
    monkeypatch.setattr(module, "run_launch", lambda path, opts: options.append(opts))
    args = [command, str(path), *flags]
    if command == "train":
        args.append("--launch")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert options[0].probe_before_plan is expected


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, []),
        ({"probe_before_plan": True}, ["eu-north-1"]),
        ({"probe_before_plan": True, "use_spot": False}, []),
        ({"probe_before_plan": True, "dry_run": True}, []),
    ],
)
def test_region_selection_only_probes_opted_in_spot_launches(
    harness, monkeypatch, overrides, expected,
) -> None:
    from datetime import UTC, datetime

    region = "eu-north-1"
    yaml_path, _ = harness
    context = run_mod._prepare_launch_context(yaml_path, run_mod.LaunchOptions(
        skip_preflight=True, db_path=yaml_path.parent / "runs.db",
        finish_by=datetime(2030, 1, 1, tzinfo=UTC), **overrides,
    ))
    calls = []
    constraints = run_mod.PlanConstraints(
        deadline_utc=context.effective_finish_by,
        now_utc=datetime.now(UTC),
    )
    monkeypatch.setattr(
        run_mod, "_build_dynamic_plan_inputs",
        lambda *a, **k: (constraints, [SimpleNamespace(cloud_region=region)]),
    )
    monkeypatch.setattr(run_mod, "_load_spot_history", lambda *a: {})
    monkeypatch.setattr(run_mod, "_load_advisor_bands", lambda *a: {})
    monkeypatch.setattr(run_mod, "_make_prober", lambda *a: object())
    monkeypatch.setattr(
        run_mod, "_probe_before_plan", lambda prober, regions, *a, **k: calls.extend(regions),
    )
    monkeypatch.setattr(
        run_mod, "_pick_region_with_dynamic_plan", lambda *a, **k: (region, True, None, None),
    )
    run_mod._select_region(context)
    assert calls == expected


@pytest.mark.parametrize("accelerators", ["T4:1.0", {"T4": 1.0}])
def test_integral_decimal_accelerator_count_is_normalized(harness, accelerators):
    yaml_path, _ = harness
    yaml_path.write_text(yaml.safe_dump(dict(JOB_YAML, resources={"accelerators": accelerators})))
    job = job_setup.job_spec_from_sky_yaml(yaml_path)
    assert (job.gpu_type, job.gpu_count) == ("T4", 1)
    assert type(job.gpu_count) is int


@pytest.mark.parametrize("resources, nodes", [({"cpus": "4+"}, 1), ({"accelerators": "T4:0.5"}, 1)])
def test_unmodeled_shapes_keep_resources_in_ordinary_launch(harness, capsys, resources, nodes):
    yaml_path, calls = harness
    yaml_path.write_text(yaml.safe_dump(dict(JOB_YAML, resources=resources, num_nodes=nodes)))
    _run(yaml_path)
    patched = yaml.safe_load(calls["launches"][0][0])
    assert patched["num_nodes"] == nodes
    assert resources.items() <= patched["resources"].items()
    [run] = _runs(yaml_path)
    assert run.baseline_cost_usd is run.estimated_cost_usd is run.actual_cost_usd is None
    assert run.baseline_co2_kg is run.estimated_co2_kg is run.actual_co2_kg is None
    assert "totals unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("deadline", [False, True])
@pytest.mark.parametrize("accelerator", ["H100:1", "A100:8"])
def test_conflicting_gpu_pin_fails_before_launch_or_probe(harness, monkeypatch, deadline, accelerator):
    yaml_path, calls = harness
    resources = {"instance_type": "p5.48xlarge", "accelerators": accelerator}
    yaml_path.write_text(yaml.safe_dump(dict(JOB_YAML, resources=resources)))
    monkeypatch.setattr(run_mod, "_make_prober", lambda *a: pytest.fail("unexpected probe"))
    with pytest.raises(typer.Exit) as exc:
        _run(yaml_path, finish_by="2099-01-01T01:00:00Z" if deadline else None, probe_before_plan=True)
    assert exc.value.exit_code == 1
    assert not calls["launches"]


def test_known_instance_only_pin(harness):
    yaml_path, _ = harness
    yaml_path.write_text(yaml.safe_dump(dict(JOB_YAML, resources={"instance_type": "p5.48xlarge"})))
    job = job_setup.job_spec_from_sky_yaml(yaml_path)
    assert (job.gpu_type, job.gpu_count) == ("H100", 8)


@pytest.mark.parametrize("resources, nodes", [({"cpus": "4+"}, 1), ({"accelerators": {"T4": 0.5}}, 1)])
def test_unmodeled_shapes_keep_resources_in_deadline_launch(harness, monkeypatch, resources, nodes):
    yaml_path, _ = harness
    yaml_path.write_text(yaml.safe_dump(dict(JOB_YAML, resources=resources, num_nodes=nodes)))
    finish_by = run_mod.datetime(2099, 1, 1, tzinfo=run_mod.UTC)
    constraints = run_mod.PlanConstraints(deadline_utc=finish_by, now_utc=run_mod.datetime.now(run_mod.UTC))
    monkeypatch.setattr(
        run_mod, "_build_dynamic_plan_inputs",
        lambda *a, **k: (constraints, [SimpleNamespace(cloud_region="eu-north-1")]),
    )
    monkeypatch.setattr(run_mod, "_load_advisor_bands", lambda *a: {})
    monkeypatch.setattr(run_mod, "_pick_region_with_dynamic_plan", lambda *a, **k: (
        "eu-north-1", False, _estimate(), None,
    ))

    def execute(job, constraints, regions, runner, *args, **kwargs):
        assert job.num_nodes == nodes
        patched = yaml.safe_load(runner._yaml_for_launch("eu-north-1", False))
        assert patched["num_nodes"] == nodes
        assert resources.items() <= patched["resources"].items()
        return run_mod.ExecutionResult(status="completed", exit_code=0)

    monkeypatch.setattr(run_mod, "_execute_dynamic_run", execute)
    _run(yaml_path, finish_by=finish_by)
    [run] = _runs(yaml_path)
    assert run.baseline_cost_usd is run.estimated_cost_usd is run.actual_cost_usd is None
    assert run.baseline_co2_kg is run.estimated_co2_kg is run.actual_co2_kg is None


@pytest.mark.parametrize("missing", ["queue", None])
def test_local_sky_capability_gate(harness, monkeypatch, missing):
    yaml_path, calls = harness
    monkeypatch.undo()
    commands = []

    def run(args, **kwargs):
        commands.append(args)
        return SimpleNamespace(
            returncode=0, stdout="--output [table|json]" if args[1] != missing else "",
        )

    monkeypatch.setattr(run_mod.subprocess, "run", run)
    if missing:
        with pytest.raises(typer.Exit):
            run_mod._require_sky_observations()
    else:
        run_mod._require_sky_observations()
    assert all(args[-1] == "--help" for args in commands)
    assert [args[1] for args in commands] == ["queue"]
    assert not calls["launches"]


def test_observation_gate_precedes_probes_and_launch(harness, monkeypatch):
    yaml_path, calls = harness
    def unsupported(**kwargs):
        raise typer.Exit(1)

    monkeypatch.setattr(run_mod, "_require_sky_observations", unsupported)
    monkeypatch.setattr(run_mod, "_select_region", lambda *a: pytest.fail("selection before capability check"))
    with pytest.raises(typer.Exit):
        _run(yaml_path, finish_by="2099-01-01T01:00:00Z", probe_before_plan=True)
    assert not calls["launches"]


@pytest.mark.parametrize("recoveries", [0, 1])
def test_default_managed_completion_reaches_ledger(harness, monkeypatch, recoveries):
    yaml_path, calls = harness

    def queue(command, **kwargs):
        assert command == ["sky", "jobs", "queue", "--all", "--refresh", "--verbose", "--output", "json"]
        assert kwargs["timeout"] == 30
        start = calls["task_start"]
        return SimpleNamespace(returncode=0, stdout=json.dumps([{
            "job_name": yaml.safe_load(calls["launches"][0][0])["name"],
            "job_id": 7, "status": "SUCCEEDED", "cloud": "aws", "region": "eu-north-1",
            "submitted_at": start.timestamp(), "start_at": start.timestamp(),
            "end_at": (start + timedelta(hours=1)).timestamp(), "recovery_count": recoveries,
        }]))

    monkeypatch.setattr(run_mod.subprocess, "run", queue)
    _run(yaml_path, checkpoint=True)
    [run] = _runs(yaml_path)
    assert calls["launches"][0][1]["managed"] is True
    assert calls["launches"][0][1].get("detach", False) is False
    assert yaml.safe_load(calls["launches"][0][0])["name"] == f"cs-{run.run_id}"
    assert run.status == "completed"
    assert run.actual_co2_kg == (None if recoveries else .9)
    assert run.actual_cost_usd == (None if recoveries else 9)
    assert run.actual_duration_hours == (None if recoveries else 1)


def test_smoke_submits_only_echo_and_creates_no_run(harness):
    yaml_path, calls = harness
    with pytest.raises(typer.Exit) as exc:
        _run(yaml_path, sky_smoke=True)
    assert exc.value.exit_code == 0
    [(patched, kwargs)] = calls["launches"]
    assert kwargs["down"]
    assert yaml.safe_load(patched)["run"].startswith("echo ")
    assert not _runs(yaml_path)


def test_train_launch_uses_the_shared_ledger(harness):
    yaml_path, calls = harness
    script = yaml_path.parent / "train.py"
    script.write_text("print('train')\n")
    result = CliRunner().invoke(app, [
        "train", str(script), "--launch", "--skip-preflight", "--no-checkpoint",
        "--accelerators", "T4:1", "--duration", "1h", "--cpus", "4", "--memory", "16",
        "--db", str(yaml_path.parent / "runs.db"),
    ])
    assert result.exit_code == 0, result.output
    [run] = _runs(yaml_path)
    assert len(calls["launches"]) == 1
    assert run.run_id == calls["decision"].run_id
    assert run.status == "completed"
    assert run.baseline_hourly_usd == pytest.approx(_t4("us-east-1"))
    assert run.baseline_region == "us-east-1" and run.baseline_forecast_source is None
    assert run.estimated_cost_usd == 10 and run.actual_cost_usd == 9
    assert yaml.safe_load(calls["launches"][0][0])["resources"]["infra"] == "aws/eu-north-1"
    assert run.baseline_cost_usd == pytest.approx(_t4("us-east-1"))
    assert calls["launches"][0][1]["managed"] is True
    assert yaml.safe_load(calls["launches"][0][0])["name"] == f"cs-{run.run_id}"


def test_foreground_interrupt_keeps_run_and_cleanup_identity(harness, monkeypatch, capsys):
    yaml_path, _ = harness

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_mod, "launch_skypilot_with_patched_yaml", interrupt)
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *_: None)
    with pytest.raises(typer.Exit) as exc:
        _run(yaml_path, use_spot=False)
    assert exc.value.exit_code == 130
    [run] = _runs(yaml_path)
    assert run.status == "interrupted"
    assert f"sky down cs-{run.run_id}" in capsys.readouterr().err


@pytest.mark.parametrize("missing_carbon", [False, True])
def test_deadline_launch_and_report_share_observed_segments(harness, monkeypatch, missing_carbon):
    from carbonsight_core.cloud.aws.prices import packaged_prices
    from carbonsight_core.estimator.carbon_model import (
        OBSERVED_EXECUTION_SEGMENTS,
        JobCarbonEstimator,
    )
    from carbonsight_core.estimator.power_model import expected_it_power_w
    from carbonsight_core.models import JobSpec
    from carbonsight_core.planning import (
        JobMode,
        RegionPlanInput,
        SchedulerCandidate,
        SchedulerDecision,
    )
    from carbonsight_core.spot_history import SpotObservationStore
    from carbonsight_core.watttime import LB_TO_KG

    yaml_path, calls = harness
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    now = t0
    deadline = t0 + timedelta(hours=8)
    baseline_region, spot_region, fallback_region = "us-east-1", "us-west-2", "eu-north-1"
    regions = {spot_region: "PACW", fallback_region: "SE"}
    first = SchedulerCandidate(spot_region, JobMode.SPOT, .2, .1, expected_lifetime_hours=4.0)
    fallback = replace(first, region=fallback_region, mode=JobMode.ON_DEMAND)
    decisions = iter((
        SchedulerDecision(first, False, "spot"),
        SchedulerDecision(None, False, "wait"),
        SchedulerDecision(fallback, True, "deadline fallback"),
    ))

    def t4(region, spot=False):
        return packaged_prices().hourly_usd(JobSpec(gpu_type="T4"), region, use_spot=spot)

    def sleep(seconds):
        nonlocal now
        if seconds == 3600:
            yaml_path.write_text(yaml.safe_dump(dict(JOB_YAML, resources={"accelerators": "H100:8"})))
        now += timedelta(seconds=seconds)

    def points(start, end, value):
        count = int((end - start).total_seconds() / 300)
        return [
            {"point_time": (start + timedelta(minutes=5 * index)).isoformat(), "value": value}
            for index in range(count)
        ]

    def get_forecast(region, **kwargs):
        return {
            "meta": {"units": "lbs_co2_per_mwh", "generated_at": t0.isoformat()},
            "data": points(t0, t0 + timedelta(hours=1), 100),
        }

    def get_historical(grid, start, end):
        return [] if missing_carbon and grid == "SE" else points(start, end, 1000)

    def rank(self, job, **kwargs):
        [run] = _runs(yaml_path)
        assert run.status == "planning" and run.cloud_region is None
        assert run.baseline_region == baseline_region and run.baseline_forecast_source == "WattTime"
        return [_estimate().model_copy(update={"cloud_region": region}) for region in regions]

    def sky(cmd, **kwargs):
        cluster = cmd[-1]
        index = int(cluster.rsplit("-", 1)[-1])
        if cmd[1] == "down":
            return SimpleNamespace(returncode=0, stdout="")
        assert cmd[:4] == ["sky", "queue", "--output", "json"]
        [run] = _runs(yaml_path)
        assert cluster == f"cs-{run.run_id}-{index}" and run.status == "running"
        _, launch = calls["launches"][index - 1]
        start = launch["submitted"] + timedelta(minutes=5)
        end = start + timedelta(minutes=10)
        return SimpleNamespace(returncode=0, stdout=json.dumps({cluster: [{
            "job_id": 1, "status": "PREEMPTED" if index == 1 else "SUCCEEDED",
            "submitted_at": launch["submitted"].timestamp(), "start_at": start.timestamp(), "end_at": end.timestamp(),
        }]}))

    def launch(patched, **kwargs):
        calls["launches"].append((patched, kwargs | {"submitted": now}))
        return 0

    def load_registry(path):
        registry = Registry()
        registry._regions = {
            ("aws", r): CloudRegionEntry(provider="aws", region_code=r, display_name=r, wt_regions=[(g, 1)])
            for r, g in {baseline_region: "PJM", **regions}.items()
        }
        return registry

    constraints = run_mod.PlanConstraints(deadline_utc=deadline, now_utc=t0)
    forecast = points(t0, deadline, 100)
    inputs = [RegionPlanInput(r, [(g, 1)], forecast) for r, g in regions.items()]
    monkeypatch.setattr(run_mod, "load_registry", load_registry)
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda cfg: SimpleNamespace(
        get_forecast=get_forecast, get_historical=get_historical,
    ))
    monkeypatch.setattr(run_mod, "JobCarbonEstimator", JobCarbonEstimator)
    monkeypatch.setattr(run_mod.AwsRegionRankingService, "collect_estimates", rank)
    monkeypatch.setattr(run_mod, "_build_dynamic_plan_inputs", lambda *a, **k: (constraints, inputs))
    monkeypatch.setattr(run_mod, "_load_advisor_bands", lambda *a: None)
    monkeypatch.setattr(run_mod, "_pick_region_with_dynamic_plan", lambda *a, **k: (
        spot_region, True, _estimate(), SimpleNamespace(total_cost_usd=.7, total_carbon_kg=.2, forecast_coverage_complete=True),
    ))
    monkeypatch.setattr(run_mod.DynamicJob, "decide", lambda *a, **k: next(decisions))
    monkeypatch.setattr(run_mod, "_make_prober", lambda *a: lambda region: run_mod.ProbeResult(region, "g4dn.xlarge", True))
    monkeypatch.setattr(run_mod, "launch_skypilot_with_patched_yaml", launch)
    monkeypatch.setattr(run_mod.subprocess, "run", sky)

    _run(yaml_path, finish_by=deadline, clock=lambda: now, sleep=sleep, poll_seconds=900, probe_before_plan=True)

    [run] = _runs(yaml_path)
    assert yaml.safe_load(yaml_path.read_text())["resources"]["accelerators"] == "H100:8"
    assert json.loads(run.job_spec_json)["gpu_type"] == "T4"
    assert run.status == "completed" and run.baseline_cost_usd == pytest.approx(t4(baseline_region))
    assert run.duration_hours == 1 and run.actual_duration_hours == pytest.approx(1 / 3)
    assert run.actual_duration_basis == OBSERVED_EXECUTION_SEGMENTS
    assert run.actual_mode == "mixed" and run.use_spot is True
    assert run.estimated_cost_usd == .7 and run.estimated_co2_kg == .2
    expected_segments = []
    for (region, mode), (patched, launch_data) in zip(
        ((spot_region, "spot"), (fallback_region, "on_demand")), calls["launches"], strict=True,
    ):
        resources = yaml.safe_load(patched)["resources"]
        assert resources["accelerators"] == "T4:1"
        assert resources["infra"] == f"aws/{region}" and (resources["use_spot"] is (mode == "spot"))
        submitted = launch_data["submitted"]
        expected_segments.append([
            region, mode, (submitted + timedelta(minutes=5)).isoformat(),
            (submitted + timedelta(minutes=15)).isoformat(),
        ])
    assert json.loads(run.actual_segments) == expected_segments
    assert calls["launches"][1][1]["submitted"] > t0 + timedelta(minutes=15)
    assert run.actual_cost_usd == pytest.approx((t4(spot_region, spot=True) + t4(fallback_region)) / 6)
    assert (run.actual_co2_kg is None) == missing_carbon
    with SpotObservationStore(yaml_path.parent / "runs.db") as store:
        observations = store.observations(spot_region, "g4dn.xlarge")
        assert {row.source for row in observations} == {"probe", "launch", "preemption"}
        assert {row.run_id for row in observations} == {run.run_id}

    result = CliRunner().invoke(app, ["report", "--db", str(yaml_path.parent / "runs.db")])
    assert result.exit_code == 0, result.output
    assert "Cost (1/1 compared)" in result.output and "+0.40 USD" in result.output
    if missing_carbon:
        assert "CO2 (0/1 compared)" in result.output
    else:
        job = run_mod.JobSpec(gpu_type="T4")
        carbon_saved = expected_it_power_w(job) / 1e6 * (100 - 1000 / 3) * LB_TO_KG
        assert "CO2 (1/1 compared)" in result.output and f"{carbon_saved:+.2f} kg" in result.output


@pytest.mark.parametrize("forecast_samples", [1, 3])
def test_unknown_runtime_round_trips_frozen_forecast_and_checks_exact_coverage(
    harness, monkeypatch, capsys, forecast_samples,
):
    yaml_path, calls = harness
    data = dict(JOB_YAML, resources={"accelerators": "T4", "region": "eu-north-1"})
    del data["duration"]
    yaml_path.write_text(yaml.safe_dump(data))
    decision = datetime(2026, 1, 1, tzinfo=UTC)
    start = decision + timedelta(minutes=45)
    end = start + timedelta(minutes=15)

    def fetch(*args, **kwargs):
        return {
            "meta": {"units": "lbs_co2_per_mwh", "generated_at": decision.isoformat()},
            "data": [
                {"point_time": (decision + timedelta(minutes=5 * i)).isoformat(), "value": 100}
                for i in range(forecast_samples)
            ],
        }

    monkeypatch.setattr(job_setup, "WattTimeClient", lambda cfg: SimpleNamespace(get_forecast=fetch))
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a: run_mod.SkyJobObservation(
        run_mod.SkyStatus.SUCCEEDED, start, end,
    ))
    monkeypatch.setattr(
        run_mod.JobCarbonEstimator, "observed_totals",
        lambda *a: run_mod.ObservedTotals(duration_hours=.25, cost_usd=.1, co2_kg=.01),
    )
    times = iter([decision, decision, end])
    _run(yaml_path, use_spot=False, clock=lambda: next(times))
    [row] = _runs(yaml_path)
    assert row.status == "completed" and row.baseline_forecast_source == "WattTime"
    assert len(calls["launches"]) == 1
    assert row.duration_hours is row.estimated_cost_usd is row.baseline_cost_usd is row.baseline_co2_kg is None
    assert row.useful_duration_hours == .25
    assert row.observed_work_baseline_cost_usd == pytest.approx(_t4("eu-north-1") * .25)
    assert (row.observed_work_baseline_co2_kg is not None) == (forecast_samples == 3)
    with RunLedger(yaml_path.parent / "runs.db") as ledger:
        summary = ledger.summary()
    assert summary.n_carbon_compared == int(forecast_samples == 3)
    assert summary.n_cost_compared == 1

    output = capsys.readouterr()
    assert "Runtime unknown" in output.err
    assert "vs estimate:" not in output.out

@pytest.mark.parametrize("use_spot", [False, True])
def test_cpu_deadline_plans_an_initial_launch_without_gpu_price(use_spot):
    now = run_mod.datetime(2026, 1, 1, tzinfo=run_mod.UTC)
    deadline = now.replace(hour=4, minute=15)
    forecast = [{"point_time": now.isoformat(), "value": 100}]
    job = run_mod.JobSpec(gpu_type="CPU", gpu_count=0, duration_hours=1)
    constraints = run_mod.PlanConstraints(now_utc=now, deadline_utc=deadline, allow_spot=use_spot)
    regional = [run_mod.RegionPlanInput("eu-north-1", [("SE", 1)], forecast)]
    result = run_mod.plan_dynamic_job(job, constraints, regional)
    assert result.deadline_met
    assert result.initial_launch is not None
    assert result.initial_launch.mode is (run_mod.JobMode.SPOT if use_spot else run_mod.JobMode.ON_DEMAND)
    assert result.events[0].event_type is run_mod.DynamicEventType.LAUNCH


@pytest.mark.parametrize(("start_offset", "end_offset"), [(-1, 10), (5, 4), (5, 21), (None, 10)])
def test_foreground_rejects_unverified_success_interval(harness, monkeypatch, capsys, start_offset, end_offset):
    yaml_path, _ = harness
    submitted = run_mod.datetime(2026, 1, 1, tzinfo=run_mod.UTC)
    observation = run_mod.SkyJobObservation(
        run_mod.SkyStatus.SUCCEEDED,
        submitted + timedelta(seconds=start_offset) if start_offset is not None else None,
        submitted + timedelta(seconds=end_offset),
    )
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a: observation)
    times = iter([submitted, submitted, submitted + timedelta(seconds=20)])
    _run(yaml_path, use_spot=False, clock=lambda: next(times))
    output = capsys.readouterr()
    assert "SkyPilot task timestamps unavailable or incomplete" in output.err
    assert "Inspect or tear down" in output.err
    assert "Cost estimate: unavailable" in output.out


@pytest.mark.parametrize("full_coverage", [True, False])
def test_deadline_plan_requires_forecast_coverage_from_every_grid(harness, monkeypatch, capsys, full_coverage):
    yaml_path, _ = harness
    yaml_path.write_text(yaml.safe_dump(dict(JOB_YAML, duration="2h")))
    start = datetime(2026, 1, 1, tzinfo=UTC)
    registry = Registry()
    registry._regions = {("aws", "eu-north-1"): CloudRegionEntry(
        provider="aws", region_code="eu-north-1", display_name="EU North",
        wt_regions=[("SE", .5), ("NORTH", .5)],
    )}

    def forecast(grid, **kwargs):
        samples = 48 if grid == "SE" or full_coverage else 1
        return {
            "meta": {"generated_at": start.isoformat(), "units": "lbs_co2_per_mwh"},
            "data_point_period_seconds": 300,
            "data": [
                {"point_time": (start + timedelta(minutes=5 * i)).isoformat(), "value": 100}
                for i in range(samples)
            ],
        }

    monkeypatch.setattr(run_mod, "load_registry", lambda path: registry)
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: SimpleNamespace(get_forecast=forecast))
    monkeypatch.setattr(run_mod, "_load_advisor_bands", lambda *args: None)
    _run(yaml_path, use_spot=False, finish_by=start + timedelta(hours=2, minutes=45), sleep=lambda _: None)

    [run] = _runs(yaml_path)
    assert run.status == "completed" and run.estimated_cost_usd > 0
    assert (run.estimated_co2_kg is not None) is full_coverage
    output = capsys.readouterr().out
    assert ("planner IT CO2=unavailable" in output) is not full_coverage


@pytest.mark.parametrize("error", [WattTimeAuthError("rejected"), WattTimeError("timed out")])
def test_advise_refuses_without_carbon_data(harness, monkeypatch, error):

    yaml_path, calls = harness

    def forecast(*args, **kwargs):
        raise error

    monkeypatch.setattr(job_setup.AwsRegionRankingService, "collect_estimates", calls["collect_estimates"])

    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: SimpleNamespace(get_forecast=forecast))
    result = CliRunner().invoke(app, ["advise", "--yaml", str(yaml_path), "--json"])
    assert result.exit_code == 1
    assert result.stdout == ""
    *_, line = result.stderr.strip().splitlines()
    assert str(error) in line


@pytest.mark.parametrize(("overrides", "managed", "warned"), [
    ({}, True, True),
    ({"checkpoint": True}, True, False),
    ({"use_spot": False}, False, False),
    ({"use_spot": False, "checkpoint": True}, False, False),
])
def test_spot_without_a_deadline_is_managed(harness, monkeypatch, capsys, overrides, managed, warned):
    yaml_path, calls = harness
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a, **k: None)
    _run(yaml_path, **overrides)
    [(patched, kwargs)] = calls["launches"]
    assert kwargs["managed"] is managed
    errors = capsys.readouterr().err
    assert ("Warning: no --checkpoint" in errors) is warned
    assert ("CARBONSIGHT_CKPT_DIR itself" in errors) is overrides.get("checkpoint", False)
    assert ("shim.py" in yaml.safe_load(patched)["run"]) is overrides.get("checkpoint", False)


@pytest.mark.parametrize(("overrides", "managed"), [({}, False), ({"managed": True}, True)])
def test_deadline_run_is_not_managed_unless_asked(harness, monkeypatch, overrides, managed):
    yaml_path, _ = harness
    seen = []

    def stop(ctx):
        seen.append(ctx.managed)
        raise typer.Exit(9)

    monkeypatch.setattr(run_mod, "_select_region", stop)
    with pytest.raises(typer.Exit):
        _run(yaml_path, finish_by=datetime(2030, 1, 1, tzinfo=UTC), dry_run=True, **overrides)
    assert seen == [managed]


def test_validate_sky_uses_a_plain_launch_dryrun(harness):
    yaml_path, calls = harness
    with pytest.raises(typer.Exit):
        _run(yaml_path, validate_sky=True)
    [(_, kwargs)] = calls["launches"]
    assert kwargs["managed"] is False and kwargs["dryrun"] is True


def _ckpt_dir(patched: str) -> str:
    return yaml.safe_load(patched)["envs"]["CARBONSIGHT_CKPT_DIR"]


@pytest.mark.parametrize(("overrides", "bucket"), [({}, "my-ckpts"), ({"checkpoint_bucket": "s3://flag-wins"}, "flag-wins")])
def test_each_run_gets_its_own_checkpoint_folder(harness, monkeypatch, capsys, overrides, bucket):
    yaml_path, calls = harness
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a, **k: None)
    for _ in range(2):
        _run(yaml_path, checkpoint=True, **overrides)
    first, second = (_ckpt_dir(patched) for patched, _ in calls["launches"])
    ids = {run.run_id for run in _runs(yaml_path)}
    assert {first, second} == {f"/ckpt/carbonsight/{run_id}" for run_id in ids} and len(ids) == 2
    assert yaml.safe_load(calls["launches"][0][0])["file_mounts"]["/ckpt"] == {
        "source": f"s3://{bucket}", "mode": "MOUNT",
    }
    assert f"Checkpoints: s3://{bucket}/carbonsight/{first.rsplit('/', 1)[1]}/" in capsys.readouterr().err


@pytest.mark.parametrize("known", [False, True])
def test_resume_reuses_the_folder_under_a_new_run_id(harness, monkeypatch, capsys, known):
    yaml_path, calls = harness
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a, **k: None)
    earlier = "gone"
    if known:
        _run(yaml_path, checkpoint=True)
        earlier = _runs(yaml_path)[0].run_id
    capsys.readouterr()

    _run(yaml_path, checkpoint=True, resume=earlier)

    assert _ckpt_dir(calls["launches"][-1][0]) == f"/ckpt/carbonsight/{earlier}"
    # Only the resumed run reads the checkpoint folder.
    assert calls["sized"] == [("my-ckpts", f"carbonsight/{earlier}/")]
    assert len({run.run_id for run in _runs(yaml_path)} - {earlier}) == 1
    errors = capsys.readouterr().err
    assert ("No local record" in errors) is not known
    assert f"Continue later with --resume {earlier}" in errors


def test_a_chain_of_resumes_stays_in_the_first_folder(harness, monkeypatch):
    yaml_path, calls = harness
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a, **k: None)
    _run(yaml_path, checkpoint=True)
    [first] = [run.run_id for run in _runs(yaml_path)]
    latest = first
    for _ in range(2):
        seen = {run.run_id for run in _runs(yaml_path)}
        _run(yaml_path, checkpoint=True, resume=latest)
        [latest] = {run.run_id for run in _runs(yaml_path)} - seen

    assert [_ckpt_dir(patched) for patched, _ in calls["launches"]] == [f"/ckpt/carbonsight/{first}"] * 3
    assert {run.checkpoint_uri for run in _runs(yaml_path)} == {f"s3://my-ckpts/carbonsight/{first}/"}


@pytest.mark.parametrize(("first_run", "resume_bucket", "message"), [
    ({}, None, "has no recorded checkpoint"),
    ({"checkpoint": True}, "other-bucket", "in bucket my-ckpts, not other-bucket"),
])
def test_resume_refuses_to_start_over(harness, monkeypatch, capsys, first_run, resume_bucket, message):
    yaml_path, calls = harness
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a, **k: None)
    _run(yaml_path, **first_run)
    [run] = _runs(yaml_path)

    with pytest.raises(typer.Exit):
        _run(yaml_path, checkpoint=True, resume=run.run_id, checkpoint_bucket=resume_bucket)

    assert message in capsys.readouterr().err
    assert len(calls["launches"]) == 1


@pytest.mark.parametrize("status", ["completed", "failed", "running", "unknown"])
def test_resume_warns_if_the_run_may_be_active(harness, monkeypatch, capsys, status):
    yaml_path, _ = harness
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a, **k: None)
    _run(yaml_path, checkpoint=True)
    [run] = _runs(yaml_path)
    with closing(sqlite3.connect(yaml_path.parent / "runs.db")) as db, db:
        db.execute("UPDATE runs SET status=?", (status,))
    capsys.readouterr()

    _run(yaml_path, checkpoint=True, resume=run.run_id)

    assert ("may still be active" in capsys.readouterr().err) is (status in {"running", "unknown"})


@pytest.mark.parametrize("flag", ["--resume", "--checkpoint-bucket", "--checkpoint-interval"])
def test_train_without_launch_rejects_checkpoint_flags(tmp_path, flag):
    script = tmp_path / "train.py"
    script.write_text("print('train')\n")
    result = CliRunner().invoke(app, ["train", str(script), flag, "5"])
    assert result.exit_code == 1
    assert "need --launch" in result.output


def test_every_launch_of_a_deadline_run_shares_the_folder(harness, monkeypatch):
    yaml_path, _ = harness
    finish_by = datetime(2099, 1, 1, tzinfo=UTC)
    constraints = run_mod.PlanConstraints(deadline_utc=finish_by, now_utc=datetime(2026, 1, 1, tzinfo=UTC))
    monkeypatch.setattr(
        run_mod, "_build_dynamic_plan_inputs",
        lambda *a, **k: (constraints, [SimpleNamespace(cloud_region="eu-north-1")]),
    )
    monkeypatch.setattr(run_mod, "_load_advisor_bands", lambda *a: {})
    monkeypatch.setattr(run_mod, "_pick_region_with_dynamic_plan", lambda *a, **k: ("eu-north-1", True, _estimate(), None))
    folders = []

    def execute(job, constraints, regions, runner, *args, **kwargs):
        folders.extend(_ckpt_dir(runner._yaml_for_launch(region, True)) for region in ("eu-north-1", "us-west-2"))
        return run_mod.ExecutionResult(status="completed", exit_code=0)

    monkeypatch.setattr(run_mod, "_execute_dynamic_run", execute)
    _run(yaml_path, finish_by=finish_by, checkpoint=True)

    [run] = _runs(yaml_path)
    assert folders == [f"/ckpt/carbonsight/{run.run_id}"] * 2


@pytest.mark.parametrize(("overrides", "mounts", "message"), [
    ({"checkpoint": True}, None, "needs your own S3 bucket"),
    ({"checkpoint": True, "checkpoint_bucket": "Bad_Name"}, None, "Not a valid S3 bucket name"),
    ({"checkpoint": True, "checkpoint_bucket": "b-ok", "resume": "../x"}, None, "--resume takes a run ID"),
    ({"checkpoint": True, "checkpoint_bucket": "b-ok"}, {"/ckpt/": "s3://d"}, "already mounts /ckpt"),
    ({"checkpoint": True, "checkpoint_bucket": "b-ok"}, {"/ckpt/data": "s3://d"}, "already mounts /ckpt/data"),
    ({"checkpoint": True, "checkpoint_bucket": "b-ok"}, {"/ckpt/.": "s3://d"}, "already mounts /ckpt/."),
    ({"checkpoint": True, "checkpoint_bucket": "b-ok"}, {"//ckpt": "s3://d"}, "already mounts //ckpt"),
    ({"checkpoint_interval": 500}, None, "need --checkpoint"),
    ({"resume": "abc"}, None, "need --checkpoint"),
    ({"checkpoint_bucket": "b-ok"}, None, "need --checkpoint"),
])
def test_bad_checkpoint_settings_stop_before_any_call(harness, monkeypatch, capsys, overrides, mounts, message):
    yaml_path, calls = harness
    if mounts:
        yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "file_mounts": mounts}))
    monkeypatch.setattr(job_setup.Config, "from_env", classmethod(lambda cls: FakeConfig(checkpoint_bucket=None)))
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: pytest.fail("WattTime was reached"))

    with pytest.raises(typer.Exit) as exc:
        _run(yaml_path, **overrides)

    assert exc.value.exit_code == 1
    [line] = capsys.readouterr().err.strip().splitlines()
    assert message in line
    assert calls["launches"] == []


def test_saved_preferences_reach_run_and_a_flag_wins(harness, monkeypatch, capsys):
    yaml_path, calls = harness
    saved = FakeConfig(use_spot=False, max_cost_premium=0.35)
    monkeypatch.setattr(job_setup.Config, "from_env", classmethod(lambda cls: saved))
    monkeypatch.setattr(run_mod.SkyRunner, "job", lambda *a, **k: None)

    _run(yaml_path)
    assert "Using your saved preference: up to 35% extra cost, on-demand." in capsys.readouterr().err
    _run(yaml_path, use_spot=True, max_cost_premium=0.2)
    assert "saved preference" not in capsys.readouterr().err

    assert [kwargs["managed"] for _, kwargs in calls["launches"]] == [False, True]


def test_missing_boto3_is_said_once(harness, monkeypatch, capsys):
    yaml_path, _ = harness
    monkeypatch.setattr(run_mod, "HAS_BOTO", False)
    for checker in ("QuotaChecker", "InstanceAvailabilityChecker", "EnabledRegionsProvider"):
        monkeypatch.setattr(run_mod, checker, lambda *a: None)
    _run(yaml_path, dry_run=True, skip_preflight=False)
    assert capsys.readouterr().err.count("AWS quota and region checks skipped") == 1


@pytest.mark.parametrize(("pin", "data_region", "normal", "reason"), [
    ("eu-north-1", None, "eu-north-1", "pinned in your job"),
    (None, "us-east-1", "us-east-1", "where your data is"),
    (None, None, None, "cheapest on-demand region"),
])
def test_deadline_plan_names_the_normal_region_and_never_launches_an_ineligible_one(
    harness, monkeypatch, capsys, pin, data_region, normal, reason,
):
    yaml_path, _ = harness
    context = run_mod._prepare_launch_context(yaml_path, run_mod.LaunchOptions(
        skip_preflight=True, db_path=yaml_path.parent / "runs.db",
        finish_by=datetime(2030, 1, 1, tzinfo=UTC), use_spot=False,
    ))
    context.explicit_region = pin
    if data_region:
        monkeypatch.setattr(run_mod.JobSpec, "data_region", property(lambda job: data_region))
    context.estimates = [_estimate().model_copy(update={"cloud_region": "us-west-2"})]
    constraints = run_mod.PlanConstraints(deadline_utc=context.effective_finish_by, now_utc=datetime.now(UTC))
    requested = []

    def build(*args, normal_region=None, **kwargs):
        requested.append(normal_region)
        return constraints, [
            SimpleNamespace(cloud_region=code) for code in dict.fromkeys(["us-west-2", normal_region])
        ]

    picked = {}

    def pick(job, estimates, plan_constraints, region_inputs, **kwargs):
        picked.update(regions=[r.cloud_region for r in region_inputs], normal=kwargs["normal"])
        return "us-west-2", False, None, None

    monkeypatch.setattr(run_mod, "_build_dynamic_plan_inputs", build)
    monkeypatch.setattr(run_mod, "_load_spot_history", lambda *a: {})
    monkeypatch.setattr(run_mod, "_load_advisor_bands", lambda *a: {})
    monkeypatch.setattr(run_mod, "_pick_region_with_dynamic_plan", pick)
    run_mod._select_region(context)

    [code] = requested
    assert normal is None or code == normal
    assert f"Normal region: {code} ({reason})." in capsys.readouterr().out
    assert picked["normal"].cloud_region == code
    assert picked["regions"] == ["us-west-2"]


@pytest.mark.parametrize("deadline", [True, False])
def test_no_spot_below_full_price(harness, monkeypatch, capsys, deadline) -> None:
    yaml_path, calls = harness
    start = datetime(2026, 1, 1, tzinfo=UTC)
    registry = Registry()
    registry._regions = {("aws", "eu-north-1"): CloudRegionEntry(
        provider="aws", region_code="eu-north-1", display_name="EU North", wt_regions=[("SE", 1.0)],
    )}
    points = [{"point_time": (start + timedelta(minutes=5 * i)).isoformat(), "value": 100} for i in range(96)]
    monkeypatch.setattr(run_mod, "load_registry", lambda path: registry)
    monkeypatch.setattr(job_setup, "WattTimeClient", lambda config: SimpleNamespace(get_forecast=lambda *a, **k: {
        "meta": {"generated_at": start.isoformat(), "units": "lbs_co2_per_mwh"},
        "data_point_period_seconds": 300, "data": points,
    }))
    monkeypatch.setattr(run_mod, "_load_advisor_bands", lambda *args: None)
    monkeypatch.setattr(run_mod.AwsRegionRankingService, "_normal_on_demand_usd", lambda *a: 0.0)

    if not deadline:
        with pytest.raises(typer.Exit):
            _run(yaml_path)
        assert "--no-spot runs on-demand" in capsys.readouterr().err
        assert calls["launches"] == []
        return
    _run(yaml_path, finish_by=start + timedelta(hours=6), sleep=lambda _: None)

    [run] = _runs(yaml_path)
    captured = capsys.readouterr()
    assert captured.err.count("No Spot region costs less than full price") == 1
    assert "--no-spot" not in captured.err
    # The preview and the launch agree.
    assert "Initial launch: eu-north-1 (on_demand)" in captured.out
    assert run.use_spot is False
    [(patched, _)] = calls["launches"]
    assert yaml.safe_load(patched)["resources"]["use_spot"] is False


@pytest.mark.parametrize(("use_spot", "spot_passes", "far_cost", "launches_far"), [
    # Passed the on-demand ranking at 19.9% over: start-up must not push it out.
    (False, True, 1.199, True),
    # Over 20% in the ranking.
    (False, True, 1.3, False),
    # Spot was ranked, so the planner's check is the only on-demand one.
    (True, True, 1.199, None),
    (True, False, 1.199, True),
])
def test_the_on_demand_cost_limit_is_checked_once(
    harness, monkeypatch, use_spot, spot_passes, far_cost, launches_far,
) -> None:
    yaml_path, _ = harness
    context = run_mod._prepare_launch_context(yaml_path, run_mod.LaunchOptions(
        skip_preflight=True, db_path=yaml_path.parent / "runs.db",
        finish_by=datetime(2030, 1, 1, tzinfo=UTC), use_spot=use_spot,
    ))

    def collect(self, job, use_spot=False, **kwargs):
        cost = {"us-east-1": 100.0 if use_spot and not spot_passes else 1.0, "eu-north-1": far_cost}
        if use_spot and not spot_passes:
            cost["eu-north-1"] = 100.0
        rows = [
            _estimate().model_copy(update={"cloud_region": region, "expected_cost_usd": usd})
            for region, usd in cost.items()
        ]
        return rows

    monkeypatch.setattr(run_mod.AwsRegionRankingService, "collect_estimates", collect)
    run_mod._collect_launch_estimates(context)
    now = datetime.now(UTC)
    constraints = run_mod.PlanConstraints(deadline_utc=context.effective_finish_by, now_utc=now)
    monkeypatch.setattr(run_mod, "_build_dynamic_plan_inputs", lambda *a, **k: (
        constraints, [SimpleNamespace(cloud_region=e.cloud_region) for e in context.estimates],
    ))
    monkeypatch.setattr(run_mod, "_load_spot_history", lambda *a: {})
    monkeypatch.setattr(run_mod, "_load_advisor_bands", lambda *a: {})
    monkeypatch.setattr(run_mod, "_pick_region_with_dynamic_plan", lambda *a, **k: ("us-east-1", False, None, None))
    run_mod._select_region(context)

    ranked = [e.cloud_region for e in context.estimates]
    premium = context.plan_constraints.max_cost_premium
    if launches_far is None:
        assert premium == 0.20
    else:
        assert premium == math.inf
        assert ("eu-north-1" in ranked) is launches_far
