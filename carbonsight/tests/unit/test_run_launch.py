"""Characterization tests for ``run_launch`` (CLI wiring in commands/run.py).

These pin the current behavior of ``run_launch`` before its signature and
phase-split refactor: exit codes, dry-run/no-exec returns, the ledger write
that happens *before* those returns, and the static launch path. All external
services (registry, WattTime, ranking, ledger, SkyPilot) are faked.
"""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
import yaml
from carbonsight_cli.commands import job_setup
from carbonsight_cli.commands import run as run_mod
from carbonsight_core.models import EstimateResult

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
    live_aws_pricing: bool = False


class FakeLedger:
    records: list = []

    def __init__(self, db_path):
        self.db_path = db_path

    def record(self, rec) -> None:
        FakeLedger.records.append(rec)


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
    """Fake every external seam of run_launch; return (yaml_path, calls dict)."""
    FakeLedger.records = []
    calls: dict = {"launches": []}

    yaml_path = tmp_path / "job.yaml"
    yaml_path.write_text(yaml.dump(JOB_YAML, sort_keys=False))
    registry_path = tmp_path / "registry.json"
    registry_path.write_text("{}")

    class FakeRegistry:
        def load_json(self, path) -> None:
            calls["registry_path"] = path

    class FakeEstimator:
        def __init__(self, watt_time):
            pass

        def observed_totals(self, *args):
            return run_mod.ObservedTotals(duration_hours=1, co2_kg=0.9, cost_usd=9.0)

    def fake_launch(patched, **kwargs):
        calls["launches"].append((patched, kwargs))
        calls["task_start"] = run_mod.datetime.now(run_mod.UTC)
        return 0

    monkeypatch.setattr(job_setup, "Registry", FakeRegistry)
    monkeypatch.setattr(
        job_setup, "resolve_registry_json_file", lambda *a, **k: registry_path
    )
    monkeypatch.setattr(
        job_setup.Config, "from_env", classmethod(lambda cls: FakeConfig())
    )
    monkeypatch.setattr(job_setup, "configure_pricing", lambda *a, **k: None)
    monkeypatch.setattr(run_mod, "WattTimeClient", lambda config: object())
    monkeypatch.setattr(
        run_mod.AwsRegionRankingService,
        "collect_estimates",
        lambda self, job, **kwargs: [_estimate()],
    )
    monkeypatch.setattr(run_mod, "RunLedger", FakeLedger)
    monkeypatch.setattr(run_mod, "launch_skypilot_with_patched_yaml", fake_launch)
    monkeypatch.setattr(run_mod, "JobCarbonEstimator", FakeEstimator)
    monkeypatch.setattr(run_mod, "_require_sky_cli", lambda: None)
    monkeypatch.setattr(run_mod, "_require_sky_observations", lambda **kw: None)
    def job(*args):
        start = calls.get("task_start")
        return run_mod.SkyJobObservation(run_mod.SkyStatus.SUCCEEDED, start, run_mod.datetime.now(run_mod.UTC))

    monkeypatch.setattr(run_mod.SkyRunner, "job", job)
    monkeypatch.setattr(run_mod.SkyRunner, "aws_region", lambda *a: None)
    return yaml_path, calls


def _run(yaml_path: Path, **overrides):
    kwargs = {
        "checkpoint": False,
        "skip_preflight": True,
        "db_path": yaml_path.parent / "runs.db",
    }
    kwargs.update(overrides)
    return run_mod.run_launch(yaml_path, run_mod.LaunchOptions(**kwargs))


def test_dry_run_prints_patched_yaml_and_still_records_run(harness, capsys) -> None:
    yaml_path, calls = harness
    _run(yaml_path, dry_run=True)
    out = capsys.readouterr().out
    assert "Patched YAML for SkyPilot (dry run)" in out
    assert calls["launches"] == []
    # Characterization: the ledger write happens before the dry-run return.
    assert len(FakeLedger.records) == 1
    assert FakeLedger.records[0].cloud_region == "eu-north-1"


def test_no_exec_prints_patched_yaml_and_skips_launch(harness, capsys) -> None:
    yaml_path, calls = harness
    _run(yaml_path, no_exec=True)
    out = capsys.readouterr().out
    assert "Skipping launch (--no-exec)" in out
    assert calls["launches"] == []
    assert len(FakeLedger.records) == 1


def test_static_launch_happy_path(harness) -> None:
    yaml_path, calls = harness
    _run(yaml_path)
    assert len(calls["launches"]) == 1
    patched, kwargs = calls["launches"][0]
    assert yaml.safe_load(patched)["resources"]["infra"] == "aws/eu-north-1"
    assert len(FakeLedger.records) == 1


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
    assert FakeLedger.records[0].cloud_region == initial[0]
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
        run_mod.AwsRegionRankingService, "collect_estimates", lambda *a, **k: [_estimate(), pinned]
    )

    _run(yaml_path)

    assert yaml.safe_load(calls["launches"][0][0])["resources"] == {
        "accelerators": "T4:1", "infra": "aws/us-east-1", "use_spot": True,
    }
    assert FakeLedger.records[0].cloud_region == "us-east-1"


def test_explicit_aws_region_limits_deadline_plan(harness, monkeypatch) -> None:
    yaml_path, calls = harness
    resources = {**JOB_YAML["resources"], "infra": "aws/eu-north-1"}
    yaml_path.write_text(yaml.safe_dump({**JOB_YAML, "resources": resources}))
    other = _estimate().model_copy(update={"cloud_region": "us-east-1"})
    monkeypatch.setattr(
        run_mod.AwsRegionRankingService, "collect_estimates", lambda *a, **k: [other, _estimate()]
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


@pytest.mark.parametrize(
    "overrides",
    [
        {"poll_seconds": 0},
        {"gpu_util": 1.5},
    ],
)
def test_validation_exits(harness, overrides) -> None:
    yaml_path, _calls = harness
    with pytest.raises(typer.Exit) as excinfo:
        _run(yaml_path, **overrides)
    assert excinfo.value.exit_code == 1


def test_missing_yaml_exits(tmp_path: Path) -> None:
    with pytest.raises(typer.Exit) as excinfo:
        run_mod.run_launch(
            tmp_path / "nope.yaml", run_mod.LaunchOptions(checkpoint=False)
        )
    assert excinfo.value.exit_code == 1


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


def test_unknown_runtime_launches_without_recording_job_totals(harness, capsys) -> None:
    yaml_path, calls = harness
    data = dict(JOB_YAML)
    del data["duration"]
    yaml_path.write_text(yaml.safe_dump(data))
    _run(yaml_path)
    assert len(calls["launches"]) == 1
    assert FakeLedger.records == []
    output = capsys.readouterr()
    assert "Runtime unknown" in output.err
    assert "vs estimate:" not in output.out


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
    monkeypatch, overrides, expected,
) -> None:
    from datetime import UTC, datetime

    region = "eu-north-1"
    context = SimpleNamespace(
        options=run_mod.LaunchOptions(**overrides),
        effective_finish_by=datetime(2030, 1, 1, tzinfo=UTC),
        effective_carbon_budget=None,
        effective_carbon_price=None,
        registry=None,
        watt_time=None,
        job=run_mod.JobSpec(gpu_type="T4"),
        estimates=[],
        db_path=None,
        config=None,
        spot_instance_type="g4dn.xlarge",
    )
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


@pytest.mark.parametrize("resources, nodes", [({"cpus": "4+"}, 1), ({"accelerators": {"T4": 1}}, 2), ({"accelerators": "T4:0.5"}, 1)])
def test_unmodeled_shapes_keep_resources_in_ordinary_launch(harness, capsys, resources, nodes):
    yaml_path, calls = harness
    yaml_path.write_text(yaml.safe_dump(dict(JOB_YAML, resources=resources, num_nodes=nodes)))
    _run(yaml_path)
    patched = yaml.safe_load(calls["launches"][0][0])
    assert patched["num_nodes"] == nodes
    assert resources.items() <= patched["resources"].items()
    assert not FakeLedger.records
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


@pytest.mark.parametrize("resources, nodes", [({"cpus": "4+"}, 1), ({"accelerators": "T4"}, 2), ({"accelerators": {"T4": 0.5}}, 1)])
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
    assert not FakeLedger.records


@pytest.mark.parametrize("missing", ["queue", "status", None])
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
            run_mod._require_sky_observations(status_required=True)
    else:
        run_mod._require_sky_observations(status_required=True)
    assert all(args[-1] == "--help" for args in commands)
    assert [args[1] for args in commands] == (["queue"] if missing == "queue" else ["queue", "status"])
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


def test_managed_completion_uses_observed_job(harness, monkeypatch):
    yaml_path, calls = harness
    outcomes = []
    monkeypatch.setattr(run_mod, "_exit_execution", outcomes.append)

    def job(runner, handle, *, managed=False):
        assert managed
        assert yaml.safe_load(calls["launches"][0][0])["name"] == handle.cluster_name
        handle.region = "eu-north-1"
        return run_mod.SkyJobObservation(
            run_mod.SkyStatus.SUCCEEDED, calls["task_start"], run_mod.datetime.now(run_mod.UTC),
        )

    monkeypatch.setattr(run_mod.SkyRunner, "job", job)
    _run(yaml_path, managed=True)
    assert calls["launches"][0][1].get("detach", False) is False
    assert outcomes[0].status == "completed"
    assert outcomes[0].totals.co2_kg == .9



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
    times = iter([submitted, submitted + timedelta(seconds=20)])
    _run(yaml_path, use_spot=False, clock=lambda: next(times))
    output = capsys.readouterr()
    assert "SkyPilot task timestamps unavailable or incomplete" in output.err
    assert "Inspect or tear down" in output.err
    assert "Cost estimate: unavailable" in output.out
