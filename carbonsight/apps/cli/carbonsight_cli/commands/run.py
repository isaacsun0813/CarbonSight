"""carbonsight run train.yaml [--dry-run] [--no-exec] [--managed] [--max-cost-premium N]"""

import codecs
import math
import os
import re
import sqlite3
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import typer
import yaml
from carbonsight_core.checkpoint import (
    CheckpointYamlPatch,
    Framework,
    apply_checkpoint_patch_to_yaml,
    build_checkpoint_config,
    build_checkpoint_yaml_patch,
    detect_framework,
    extract_script_path_from_run_command,
    shim_local_path,
)
from carbonsight_core.cloud.aws.availability import InstanceAvailabilityChecker
from carbonsight_core.cloud.aws.enabled_regions import EnabledRegionsProvider
from carbonsight_core.cloud.aws.gpu_catalog import (
    aws_gpu_instance_spec,
    aws_job_estimate_unavailable,
)
from carbonsight_core.cloud.aws.probe import CAPACITY_ERROR_CODES, ProbeResult, SpotLaunchProbe
from carbonsight_core.cloud.aws.quota import QuotaChecker
from carbonsight_core.cloud.aws.spot_advisor import SpotAdvisorError, fetch_advisor_bands
from carbonsight_core.cloud.aws.spot_placement import get_spot_placement_scores
from carbonsight_core.config import Config
from carbonsight_core.estimator.carbon_model import JobCarbonEstimator
from carbonsight_core.estimator.pricing import estimate_cost_usd
from carbonsight_core.mapping.registry import Registry
from carbonsight_core.models import EstimateResult, JobSpec
from carbonsight_core.planning import (
    ADVISOR_BAND_LABELS,
    DynamicEventType,
    DynamicJob,
    DynamicPlanEvent,
    DynamicPlanResult,
    JobMode,
    JobRuntimeState,
    PlanConstraints,
    RegionPlanInput,
    SpotObservation,
    build_region_plan_inputs,
    plan_dynamic_job,
)
from carbonsight_core.planning.survival import (
    ASSUMED_SPOT_MEAN_LIFETIME_HOURS,
    DEFAULT_BUCKET_HOURS,
    NelsonAalenModel,
    VirtualInstanceTracker,
    replay_observations,
)
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.scheduler import pick_lowest_carbon_start
from carbonsight_core.spot_history import SpotObservationStore, StoredObservation
from carbonsight_core.tracking import RunLedger, RunRecord
from carbonsight_core.watttime import WattTimeClient, WattTimeError

from carbonsight_cli.commands.job_setup import (
    carbonsight_block_from_yaml,
    ensure_job_inputs,
    load_config,
    load_job_spec,
    load_registry,
    parse_duration_hours,
    parse_finish_by,
    resolve_carbon_budget_kg,
    resolve_carbon_price,
    resolve_finish_by,
    resolve_registry_file,
    strip_carbonsight_only_yaml_keys,
)

BASELINE_REGION = "us-east-1"
MAX_ORDINARY_SPOT_REGIONS = 5


def _echo_dynamic_plan(
    dyn, *, title: str = "Dynamic plan (advisory simulation)", show_totals: bool = True,
) -> None:
    """Print concise dynamic plan trajectory using deterministic expected IT power."""
    typer.echo(f"\n{title}:")
    typer.echo(f"  Deadline met: {dyn.deadline_met}")
    if show_totals:
        typer.echo(
            f"  Cost: ${dyn.total_cost_usd:.2f}  IT carbon (planner): {dyn.total_carbon_kg:.2f}kg"
        )
        if not dyn.carbon_budget_met:
            typer.echo("  Carbon budget exceeded")
    if dyn.initial_launch:
        typer.echo(
            f"  Initial launch: {dyn.initial_launch.region} "
            f"({dyn.initial_launch.mode.value})"
        )
    for ev in dyn.events[:12]:
        typer.echo(
            f"  {ev.time_utc:%Y-%m-%d %H:%M}Z {ev.event_type.value} "
            f"{ev.region or '-'} progress={ev.progress_hours:.2f}h"
        )
    if len(dyn.events) > 12:
        typer.echo(f"  ... {len(dyn.events) - 12} more events")


def _apply_cloud_region_to_resources(
    resources: dict,
    cloud: str,
    region: str,
    *,
    use_spot: bool = False,
    force_on_demand: bool = False,
) -> None:
    """Set SkyPilot ``resources.infra`` and drop legacy cloud/region/zone keys.

    ``force_on_demand`` writes ``use_spot: false`` so a YAML that already says spot cannot
    override an on-demand launch chosen by the planner.
    """
    resources["infra"] = f"{cloud}/{region}"
    for key in ("cloud", "region", "zone"):
        resources.pop(key, None)
    if use_spot:
        resources["use_spot"] = True
    elif force_on_demand:
        resources["use_spot"] = False


def patch_sky_yaml_with_cloud_region(
    yaml_path: Path,
    cloud: str,
    region: str,
    *,
    use_spot: bool = False,
    force_on_demand: bool = False,
) -> str:
    """Inject resources.infra (cloud/region) into SkyPilot YAML; return SkyPilot-ready text."""
    data = yaml.safe_load(yaml_path.read_text()) or {}
    if "resources" not in data:
        data["resources"] = {}
    _apply_cloud_region_to_resources(
        data["resources"], cloud, region, use_spot=use_spot, force_on_demand=force_on_demand,
    )
    return yaml.dump(
        strip_carbonsight_only_yaml_keys(data),
        default_flow_style=False,
        sort_keys=False,
    )


def _require_sky_cli() -> None:
    sky_check = subprocess.run(["sky", "--version"], capture_output=True)
    if sky_check.returncode != 0:
        typer.echo(
            "SkyPilot not found. Install it with: pip install skypilot[aws]",
            err=True,
        )
        raise typer.Exit(1)


def launch_skypilot_with_patched_yaml(
    patched_yaml: str,
    *,
    managed: bool,
    yes: bool,
    dryrun: bool = False,
    down: bool = False,
    cwd: Path | None = None,
    detach: bool = False,
    cluster_name: str | None = None,
    idle_minutes_to_autostop: int | None = None,
    output_chunks: list[str] | None = None,
) -> int:
    """
    Write YAML to temp file, run sky launch or sky jobs launch. Returns process exit code.

    ``detach`` (``-d``), ``cluster_name`` (``-c``) and ``idle_minutes_to_autostop`` (``-i``)
    apply to plain ``sky launch`` only; they let a caller submit the job and poll it.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(patched_yaml)
        tmp_path = Path(f.name)

    try:
        cmd = ["sky", "jobs", "launch"] if managed else ["sky", "launch"]
        if yes:
            cmd.append("--yes")
        if dryrun:
            cmd.append("--dryrun")
        if down:
            cmd.append("--down")
        if not managed:
            if detach:
                cmd.append("--detach-run")
            if cluster_name:
                cmd.extend(["--cluster", cluster_name])
            if idle_minutes_to_autostop is not None:
                cmd.extend(["--idle-minutes-to-autostop", str(idle_minutes_to_autostop)])
        cmd.append(str(tmp_path))

        typer.echo(f"Running: {' '.join(cmd)}")
        if output_chunks is None:
            return subprocess.run(cmd, cwd=cwd).returncode
        with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            assert process.stdout is not None
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            while chunk := process.stdout.read1(4096):
                text = decoder.decode(chunk)
                output_chunks.append(text)
                typer.echo(text, nl=False)
            tail = decoder.decode(b"", final=True)
            output_chunks.append(tail)
            typer.echo(tail, nl=False)
            return process.wait()
    finally:
        tmp_path.unlink(missing_ok=True)


def build_patched_yaml_text(
    yaml_path: Path,
    cloud: str,
    region: str,
    *,
    use_spot: bool = False,
    ckpt_patch: CheckpointYamlPatch | None = None,
    force_on_demand: bool = False,
) -> str:
    """SkyPilot-ready YAML text for one launch: cloud/region, spot flag, optional checkpoint patch."""
    if ckpt_patch is None:
        return patch_sky_yaml_with_cloud_region(
            yaml_path, cloud, region, use_spot=use_spot, force_on_demand=force_on_demand,
        )
    data = yaml.safe_load(yaml_path.read_text()) or {}
    if "resources" not in data:
        data["resources"] = {}
    _apply_cloud_region_to_resources(
        data["resources"], cloud, region, use_spot=use_spot, force_on_demand=force_on_demand,
    )
    data = apply_checkpoint_patch_to_yaml(data, ckpt_patch)
    return yaml.dump(
        strip_carbonsight_only_yaml_keys(data),
        default_flow_style=False,
        sort_keys=False,
    )


# --- Real SkyPilot execution for the dynamic (deadline) path -------------------------------

Clock = Callable[[], datetime]
Sleep = Callable[[float], None]
# Launch-then-terminate probe for one cloud region; injectable for tests.
Prober = Callable[[str], ProbeResult]

# Job states printed by ``sky queue`` and how the dynamic loop treats them.
_SKY_JOB_STATES = frozenset({
    "INIT", "PENDING", "SETTING_UP", "RUNNING",
    "SUCCEEDED", "FAILED", "FAILED_SETUP", "FAILED_DRIVER", "CANCELLED",
})
_SKY_CLUSTER_STATES = frozenset({"UP", "INIT", "STOPPED"})

AUTOSTOP_IDLE_MINUTES = 10


class SkyStatus(StrEnum):
    """What the dynamic loop sees for the launched job."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PREEMPTED = "preempted"
    FAILED = "failed"
    UNKNOWN = "unknown"


_SKY_JOB_TO_STATUS = {
    "INIT": SkyStatus.RUNNING,
    "PENDING": SkyStatus.RUNNING,
    "SETTING_UP": SkyStatus.RUNNING,
    "RUNNING": SkyStatus.RUNNING,
    "SUCCEEDED": SkyStatus.SUCCEEDED,
    "FAILED": SkyStatus.FAILED,
    "FAILED_SETUP": SkyStatus.FAILED,
    "FAILED_DRIVER": SkyStatus.FAILED,
    "CANCELLED": SkyStatus.FAILED,
}


def parse_sky_queue_job_state(text: str) -> str | None:
    """First job state token found in ``sky queue <cluster>`` output (one job per cluster)."""
    for line in text.splitlines():
        for token in line.split():
            if token in _SKY_JOB_STATES:
                return token
    return None


def parse_sky_cluster_status(text: str, cluster_name: str) -> str | None:
    """Cluster state (UP / INIT / STOPPED) for ``cluster_name`` in ``sky status`` output, else None."""
    for line in text.splitlines():
        tokens = line.split()
        if tokens and tokens[0] == cluster_name:
            for token in tokens[1:]:
                if token in _SKY_CLUSTER_STATES:
                    return token
    return None


def _sky_cluster_absent(text: str, cluster_name: str) -> bool:
    absent_messages = {f"Cluster {cluster_name!r} not found.", "No existing clusters."}
    return bool(absent_messages.intersection(text.splitlines()))


@dataclass(frozen=True, slots=True)
class SkyHandle:
    """One launched SkyPilot cluster."""

    cluster_name: str
    region: str
    mode: JobMode


class SkyLaunchUncertainError(Exception):
    def __init__(self, handle: SkyHandle) -> None:
        self.handle = handle
        super().__init__(f"launch failed for {handle.region}; check cluster {handle.cluster_name}")


class SkyRunner:
    """Launch, poll and tear down one SkyPilot cluster per launch (subprocess boundary)."""

    def __init__(
        self,
        yaml_for_launch: Callable[[str, bool], str],
        *,
        cwd: Path | None,
        run_id: str,
        yes: bool = False,
        idle_minutes_to_autostop: int = AUTOSTOP_IDLE_MINUTES,
        run_fn: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        launch_fn: Callable[..., int] = launch_skypilot_with_patched_yaml,
    ) -> None:
        self._yaml_for_launch = yaml_for_launch
        self._cwd = cwd
        self._run_id = run_id
        self._yes = yes
        self._idle_minutes = idle_minutes_to_autostop
        self._run_fn = run_fn
        self._launch_fn = launch_fn
        self._launches = 0

    def launch(self, region: str, mode: JobMode) -> SkyHandle | None:
        """Submit detached. Return None for a confirmed Spot provisioning capacity failure."""
        self._launches += 1
        handle = SkyHandle(
            cluster_name=f"cs-{self._run_id}-{self._launches}", region=region, mode=mode,
        )
        patched = self._yaml_for_launch(region, mode == JobMode.SPOT)
        # Autodown after idle is the safety net if this process dies; teardown() is the normal path.
        output: list[str] = []
        code = self._launch_fn(
            patched,
            managed=False,
            yes=self._yes,
            down=True,
            cwd=self._cwd,
            detach=True,
            cluster_name=handle.cluster_name,
            idle_minutes_to_autostop=self._idle_minutes,
            output_chunks=output,
        )
        if code != 0:
            diagnostic = "".join(output)
            aws_codes = set(re.findall(r"An error occurred \(([^)]+)\) when calling", diagnostic))
            if (
                mode is JobMode.SPOT
                and "Failed to provision all possible launchable resources." in diagnostic
                and aws_codes
                and aws_codes <= CAPACITY_ERROR_CODES
            ):
                status = self._run_fn(
                    ["sky", "status", "--refresh", handle.cluster_name],
                    capture_output=True,
                    text=True,
                )
                if status.returncode == 0 and _sky_cluster_absent(status.stdout, handle.cluster_name):
                    self._yes = True
                    return None
            raise SkyLaunchUncertainError(handle)
        # The user confirmed the first launch; do not re-prompt on relaunches in an unattended loop.
        self._yes = True
        return handle

    def poll(self, handle: SkyHandle) -> SkyStatus:
        """Job state from ``sky queue``; if the cluster is unreachable, tell preemption from a blip."""
        queue = self._run_fn(
            ["sky", "queue", handle.cluster_name], capture_output=True, text=True,
        )
        if queue.returncode == 0:
            job_state = parse_sky_queue_job_state(queue.stdout)
            return _SKY_JOB_TO_STATUS.get(job_state, SkyStatus.UNKNOWN)
        status = self._run_fn(
            ["sky", "status", "--refresh", handle.cluster_name],
            capture_output=True,
            text=True,
        )
        if status.returncode != 0:
            return SkyStatus.UNKNOWN
        if (
            _sky_cluster_absent(status.stdout, handle.cluster_name)
            or parse_sky_cluster_status(status.stdout, handle.cluster_name) == "STOPPED"
        ):
            return SkyStatus.PREEMPTED
        return SkyStatus.UNKNOWN

    def teardown(self, handle: SkyHandle) -> None:
        """Best-effort ``sky down``; never raises."""
        result = self._run_fn(
            ["sky", "down", "--yes", handle.cluster_name], capture_output=True, text=True,
        )
        if result.returncode != 0:
            typer.echo(
                f"Warning: `sky down {handle.cluster_name}` failed; check for a leftover cluster.",
                err=True,
            )


@dataclass(slots=True)
class DynamicLoopOutcome:
    """Result of the dynamic event loop."""

    state: JobRuntimeState
    handle: SkyHandle | None = None
    failed: str | None = None
    interrupted: bool = False
    # (cloud_region, start_utc, end_utc) for each launched segment, from the real clock.
    segments: list[tuple[str, datetime, datetime]] = field(default_factory=list)


def _probe_once(prober: Prober, region: str) -> bool | None:
    """Probe one region; True/False when conclusive, None (not recorded) otherwise."""
    result = prober(region)
    if result.terminate_error:
        typer.echo(
            f"Warning: probe instance {result.instance_id} in {region} may still be running "
            f"({result.terminate_error}); terminate it manually.",
            err=True,
        )
    if result.available is None:
        typer.echo(f"Probe {region}: inconclusive, not recorded ({result.detail})", err=True)
        return None
    typer.echo(f"Probe {region}: {'spot available' if result.available else 'no spot capacity'}")
    return result.available


def _probe_before_plan(
    prober: Prober,
    regions: Sequence[str],
    history: dict[str, list[SpotObservation]],
    *,
    store_path: Path,
    instance_type: str,
    advisor_bands: Mapping[str, int] | None,
    now: datetime,
) -> None:
    """
    One AWS probe per region, run once just before planning.

    Results are appended to ``history`` (so the advisory simulation and the real loop both see
    them) and saved to the local store with the advisor band, like any other observation.
    """
    store: SpotObservationStore | None = None
    try:
        store = SpotObservationStore(store_path)
    except (sqlite3.Error, OSError) as err:
        typer.echo(f"Warning: spot history not persisted ({err}).", err=True)
    try:
        for region in regions:
            available = _probe_once(prober, region)
            if available is None:
                continue
            obs = SpotObservation(now, available, "probe")
            history.setdefault(region, []).append(obs)
            if store is not None:
                try:
                    store.add(
                        StoredObservation(
                            observed_utc=now,
                            region=region,
                            instance_type=instance_type,
                            available=available,
                            source="probe",
                            advisor_band=(advisor_bands or {}).get(region),
                        )
                    )
                except sqlite3.Error as err:
                    typer.echo(f"Warning: probe not persisted ({err}).", err=True)
    finally:
        if store is not None:
            store.close()


def _make_prober(config: Config, gpu_type: str, instance_type: str) -> Prober | None:
    """Launch-then-terminate spot probe for the catalog instance type, or None if unknown."""
    if not instance_type:
        typer.echo(
            f"Warning: no EC2 instance type known for {gpu_type!r}; probing disabled.", err=True
        )
        return None
    spot_probe = SpotLaunchProbe(config)
    typer.echo(
        f"Probing spot capacity by launching {instance_type} and terminating it immediately. "
        "This bills real instances and needs vCPU quota."
    )
    return lambda probe_region: spot_probe.probe(probe_region, gpu_type)


def _run_dynamic_loop(
    dyn: DynamicJob,
    state: JobRuntimeState,
    runner: SkyRunner,
    *,
    clock: Clock,
    sleep: Sleep,
    poll_seconds: float,
    idle_tick_hours: float,
    max_launch_failures: int = 5,
    max_unknown_polls: int = 10,
    spot_regions: Sequence[str] | None = None,
) -> DynamicLoopOutcome:
    """
    Time-constrained loop that routes each iteration to the matching ``DynamicJob`` method.

    All scheduling decisions stay in ``DynamicJob``; this function only observes the clock and
    the cluster (via ``runner``) and performs the launch/teardown side effects.
    """
    deadline = dyn.constraints.deadline_utc
    out = DynamicLoopOutcome(state=state)
    handle: SkyHandle | None = None
    seg_start: datetime | None = None
    launch_failures = 0
    unknown_polls = 0
    failed_spot_regions: set[str] = set()

    try:
        while not dyn.completed:
            now = clock()
            if now >= deadline:
                break

            if state.mode != JobMode.IDLE:
                assert handle is not None
                status = runner.poll(handle)
                if status is SkyStatus.UNKNOWN:
                    unknown_polls += 1
                    if unknown_polls > max_unknown_polls:
                        out.failed = f"could not read job status on {handle.cluster_name}"
                        break
                    sleep(poll_seconds)
                    continue
                unknown_polls = 0
                if status is SkyStatus.FAILED:
                    out.failed = f"job failed on {handle.cluster_name}"
                    break

                tick_hours = max((now - state.now_utc).total_seconds() / 3600.0, 0.0)
                if status is SkyStatus.PREEMPTED:
                    runner.teardown(handle)
                    if seg_start is not None:
                        out.segments.append((handle.region, seg_start, now))
                    handle, seg_start = None, None
                    state = dyn.advance_work(
                        replace(state, now_utc=now), tick_hours, preempted=True,
                    )
                elif status is SkyStatus.SUCCEEDED:
                    state = dyn.advance_work(state, tick_hours, completed=True)
                    runner.teardown(handle)
                    if seg_start is not None:
                        out.segments.append((handle.region, seg_start, now))
                    handle, seg_start = None, None
                else:
                    state = dyn.advance_work(state, tick_hours)
                sleep(poll_seconds)
                continue

            state = replace(state, now_utc=now)
            if spot_regions is None:
                decision = dyn.decide(state)
            else:
                remaining_regions = [r for r in spot_regions if r not in failed_spot_regions]
                decision = dyn.decide(state, spot_regions=remaining_regions)
            chosen = decision.chosen

            if chosen is None:
                state = dyn.wait_tick(state, decision, idle_tick_hours)
                sleep(idle_tick_hours * 3600.0)
                continue

            try:
                new_handle = runner.launch(chosen.region, chosen.mode)
            except SkyLaunchUncertainError as exc:
                out.failed = str(exc)
                break
            if new_handle is None:
                launch_failures += 1
                if chosen.mode == JobMode.SPOT:
                    failed_spot_regions.add(chosen.region)
                    dyn.trackers[chosen.region].record_probe(
                        now, available=False, source="launch"
                    )
                dyn.events.append(
                    DynamicPlanEvent(
                        time_utc=now,
                        event_type=DynamicEventType.IDLE,
                        region=chosen.region,
                        mode=JobMode.IDLE,
                        progress_hours=state.progress_hours,
                        cost_usd_delta=0.0,
                        carbon_kg_delta=0.0,
                        notes=f"launch failed: {chosen.region} {chosen.mode.value}",
                    )
                )
                if launch_failures >= max_launch_failures:
                    out.failed = f"launch failed {launch_failures} times in a row"
                    break
                sleep(poll_seconds)
                continue

            launch_failures = 0
            failed_spot_regions.clear()
            handle = new_handle
            if decision.safety_net:
                state = dyn.fallback_to_ondemand(state, decision, run_to_completion=False)
            else:
                state = dyn.launch_instance(state, decision)
            seg_start = clock()
            state = replace(state, now_utc=seg_start)
            sleep(poll_seconds)
    except KeyboardInterrupt:
        out.interrupted = True

    if handle is not None and seg_start is not None:
        end = clock()
        if end > seg_start:
            out.segments.append((handle.region, seg_start, end))
    out.state = state
    out.handle = handle
    return out


def _echo_actual_segments(
    job: JobSpec,
    watt_time: WattTimeClient,
    region_inputs: list[RegionPlanInput],
    segments: list[tuple[str, datetime, datetime]],
) -> None:
    """Sum historical-MOER carbon over each launched segment (estimates, not certified)."""
    if not segments:
        return
    wt_regions = {r.cloud_region: r.watttime_regions for r in region_inputs}
    estimator = JobCarbonEstimator(watt_time)
    total_co2 = 0.0
    total_cost = 0.0
    total_hours = 0.0
    for region, start, end in segments:
        try:
            actual = estimator.compute_actual_run(
                job=job,
                cloud="aws",
                cloud_region=region,
                watttime_regions=wt_regions[region],
                actual_start=start,
                actual_end=end,
                estimated_co2_kg=0.0,
            )
        except (KeyError, ValueError, WattTimeError) as err:
            typer.echo(f"Warning: could not compute actual CO₂ for {region}: {err}", err=True)
            continue
        total_co2 += actual.actual_co2_kg
        total_cost += actual.actual_cost_usd
        total_hours += actual.actual_duration_hours
    typer.echo(
        f"\nActual IT CO₂ (estimate over {len(segments)} segment(s)): {total_co2:.3f}kg | "
        f"Instance time: {total_hours:.1f}h | Cost: ${total_cost:.2f}"
    )


def _execute_dynamic_run(
    job: JobSpec,
    constraints: PlanConstraints,
    region_inputs: list[RegionPlanInput],
    runner: SkyRunner,
    watt_time: WattTimeClient,
    *,
    poll_seconds: float,
    idle_tick_hours: float,
    clock: Clock,
    sleep: Sleep,
    spot_regions: Sequence[str] | None = None,
    observations: Mapping[str, Sequence[SpotObservation]] | None = None,
    on_observation: Callable[[str, SpotObservation], None] | None = None,
    advisor_bands: Mapping[str, int] | None = None,
) -> int:
    """Run the dynamic loop against a real cluster. Returns a process exit code."""
    t0 = clock()  # time snapshot: constraints and DynamicJob are anchored here
    constraints = replace(constraints, now_utc=t0)
    events: list[DynamicPlanEvent] = []
    bucket_hours = DEFAULT_BUCKET_HOURS
    dyn = DynamicJob(
        job,
        constraints,
        region_inputs,
        events,
        simulate_preemption=False,
        observations=observations,
        on_observation=on_observation,
        lifetime_bucket_hours=bucket_hours,
        advisor_bands=advisor_bands,
    )
    state = dyn.make_initial_state()

    typer.echo(
        f"\nDynamic run: deadline {constraints.deadline_utc.isoformat()}, "
        f"polling every {poll_seconds:g}s, idle tick {idle_tick_hours:g}h."
    )
    _echo_lifetime_prior(observations, bucket_hours, advisor_bands)
    outcome = _run_dynamic_loop(
        dyn,
        state,
        runner,
        clock=clock,
        sleep=sleep,
        poll_seconds=poll_seconds,
        idle_tick_hours=idle_tick_hours,
        spot_regions=spot_regions,
    )
    result = dyn.finalize(outcome.state)
    modeled = aws_job_estimate_unavailable(job) is None
    _echo_dynamic_plan(
        result, title="Dynamic run (events; planner IT carbon is deterministic)", show_totals=modeled,
    )
    if modeled:
        _echo_actual_segments(job, watt_time, region_inputs, outcome.segments)

    if outcome.handle is not None:
        name = outcome.handle.cluster_name
        typer.echo(
            f"Warning: cluster {name} is still up. Inspect or tear it down with: sky down {name}",
            err=True,
        )
    if outcome.interrupted:
        typer.echo("Interrupted.", err=True)
        return 130
    if outcome.failed:
        typer.echo(f"Error: {outcome.failed}", err=True)
        return 1
    if not result.deadline_met:
        typer.echo("Error: finish-by deadline reached before the job finished.", err=True)
        return 1
    if (
        constraints.carbon_budget_kg is not None
        and result.total_carbon_kg > constraints.carbon_budget_kg
    ):
        typer.echo(
            f"Warning: planner IT carbon {result.total_carbon_kg:.2f}kg exceeds budget "
            f"{constraints.carbon_budget_kg:.2f}kg.",
            err=True,
        )
    return 0


def _resolve_db_path(db_opt: Path | None) -> Path:
    if db_opt is not None:
        return db_opt
    env = os.environ.get("CARBONSIGHT_DB")
    if env:
        return Path(env)
    return Path.home() / ".carbonsight" / "runs.db"


def _load_spot_history(
    db_path: Path,
    regions: Sequence[str],
    instance_type: str,
) -> dict[str, list[SpotObservation]]:
    """Read-only history for the candidate regions; empty (with a warning) if unreadable."""
    if not instance_type:
        return {}
    try:
        with SpotObservationStore(db_path) as store:
            return store.history_for(regions, instance_type)
    except (sqlite3.Error, OSError) as err:
        typer.echo(f"Warning: could not read spot history ({err}); using assumed prior.", err=True)
        return {}


def _load_advisor_bands(instance_type: str, regions: Sequence[str]) -> dict[str, int] | None:
    """
    Spot Advisor bands for the candidate regions, or None (fail open) if unavailable.

    The advisor JSON is undocumented and coarse, so it only tilts the lifetime prior between
    regions (relative weights); it never sets an absolute number of hours.
    """
    if not instance_type:
        return None
    try:
        bands = fetch_advisor_bands(instance_type, regions)
    except SpotAdvisorError as err:
        typer.echo(f"Warning: spot advisor unavailable ({err}); using the flat assumed prior.", err=True)
        return None
    shown = ", ".join(f"{r} {ADVISOR_BAND_LABELS[b]}" for r, b in sorted(bands.items())) or "none listed"
    typer.echo(
        f"Spot advisor bands for {instance_type} (trailing 30 days; used only as relative "
        f"regional weights, not hours): {shown}"
    )
    return bands


def _echo_lifetime_prior(
    observations: Mapping[str, Sequence[SpotObservation]] | None,
    bucket_hours: float,
    advisor_bands: Mapping[str, int] | None = None,
) -> None:
    """One line saying where the spot lifetime estimate comes from."""
    trackers: list[VirtualInstanceTracker] = []
    for region, obs in (observations or {}).items():
        tracker = VirtualInstanceTracker(
            region=region, model=NelsonAalenModel(bucket_hours=bucket_hours)
        )
        replay_observations(tracker, obs)
        trackers.append(tracker)
    n_obs = sum(len(t.observations) for t in trackers)
    n_samples = sum(t.model.n_samples for t in trackers)
    if n_samples:
        detail = (
            f"from {n_obs} observations in local history ({n_samples} lifetime samples, "
            f"{len(trackers)} region(s)); not AWS-published data"
        )
    elif n_obs:
        detail = (
            f"assumed default {ASSUMED_SPOT_MEAN_LIFETIME_HOURS:g}h "
            f"({n_obs} observations, no lifetime samples yet)"
        )
    else:
        detail = f"assumed default {ASSUMED_SPOT_MEAN_LIFETIME_HOURS:g}h (no observations)"
    if advisor_bands is not None:
        detail += "; regional prior scaled by advisor band"
    typer.echo(f"Spot lifetime prior: {detail}")


def _echo_finish_by_source(effective_finish_by: datetime, cli_finish_by: datetime | None) -> None:
    source = "CLI" if cli_finish_by is not None else "YAML"
    typer.echo(f"Finish-by ({source}): {effective_finish_by.isoformat()}")


def _build_dynamic_plan_inputs(
    reg: Registry,
    watt_time: WattTimeClient,
    job: JobSpec,
    estimates: list[EstimateResult],
    *,
    now_utc: datetime,
    effective_finish_by: datetime,
    effective_carbon_budget: float | None,
    effective_carbon_price: float,
    max_cost_premium: float,
) -> tuple[PlanConstraints, list[RegionPlanInput]]:
    """Constraints (deadline = finish-by) and per-region WattTime forecasts for dynamic planning."""
    if effective_finish_by <= now_utc:
        typer.echo("Error: finish-by must be in the future.", err=True)
        raise typer.Exit(1)

    visible, _, _ = AwsRegionRankingService.rank_greenest_first_then_cost_ceiling(
        estimates, max_cost_premium,
    )
    allowed = frozenset(e.cloud_region for e in visible)
    constraints = PlanConstraints.from_finish_by(
        effective_finish_by,
        now_utc,
        carbon_budget_kg=effective_carbon_budget,
        max_cost_premium=max_cost_premium,
        lambda_co2_usd_per_kg=effective_carbon_price,
    )
    try:
        region_inputs = build_region_plan_inputs(
            reg, watt_time, job, constraints, region_codes=allowed,
        )
    except WattTimeError as err:
        typer.echo(f"Error fetching forecasts for dynamic plan: {err}", err=True)
        raise typer.Exit(1)
    if not region_inputs:
        typer.echo("No regions with WattTime forecasts for dynamic planning.", err=True)
        raise typer.Exit(1)
    return constraints, region_inputs


def _pick_region_with_dynamic_plan(
    job: JobSpec,
    estimates: list[EstimateResult],
    constraints: PlanConstraints,
    region_inputs: list[RegionPlanInput],
    *,
    effective_finish_by: datetime,
    observations: Mapping[str, Sequence[SpotObservation]] | None = None,
    lifetime_bucket_hours: float = DEFAULT_BUCKET_HOURS,
    advisor_bands: Mapping[str, int] | None = None,
) -> tuple[str, bool, EstimateResult, DynamicPlanResult]:
    # Same read-only history as the real loop; the simulation never persists anything.
    _echo_lifetime_prior(observations, lifetime_bucket_hours, advisor_bands)
    dyn = plan_dynamic_job(
        job,
        constraints,
        region_inputs,
        observations=observations,
        lifetime_bucket_hours=lifetime_bucket_hours,
        advisor_bands=advisor_bands,
    )
    modeled = aws_job_estimate_unavailable(job) is None
    _echo_dynamic_plan(dyn, show_totals=modeled)
    if not dyn.deadline_met or dyn.initial_launch is None:
        typer.echo("Dynamic plan: no feasible launch before finish-by.", err=True)
        raise typer.Exit(1)
    if not dyn.carbon_budget_met:
        typer.echo(
            f"Dynamic plan: finishes before finish-by but planner IT carbon "
            f"{dyn.total_carbon_kg:.2f}kg exceeds the budget "
            f"{constraints.carbon_budget_kg:.2f}kg.",
            err=True,
        )
        raise typer.Exit(1)

    region = dyn.initial_launch.region
    use_spot = dyn.initial_launch.mode == JobMode.SPOT
    best = next((e for e in estimates if e.cloud_region == region), None)
    if best is None:
        typer.echo(f"No estimate row for planned region {region}.", err=True)
        raise typer.Exit(1)

    typer.echo(
        f"\nChosen (dynamic): aws/{region}  "
        f"mode={dyn.initial_launch.mode.value}  "
        f"finish-by={effective_finish_by.isoformat()}" + (
            f"  planner IT CO2={dyn.total_carbon_kg:.2f}kg  "
            f"ranking IT CO2 mean={best.expected_co2_kg_mean:.2f}kg" if modeled else ""
        )
    )
    return region, use_spot, best, dyn


def _pick_static_region(
    estimates: list[EstimateResult],
    max_cost_premium: float,
    *,
    preferred_region: str | None = None,
    show_totals: bool = True,
) -> tuple[str, str, EstimateResult]:
    best = next((row for row in estimates if row.cloud_region == preferred_region), None)
    if best is None:
        best = AwsRegionRankingService.pick_best_region_for_launch(estimates, max_cost_premium)
    if best is None:
        typer.echo("No region selected.", err=True)
        raise typer.Exit(1)
    typer.echo(
        f"\nChosen: {best.cloud}/{best.cloud_region}" + (
            f"  IT CO2 mean (ranking)={best.expected_co2_kg_mean:.2f}kg  "
            f"Cost=${best.expected_cost_usd:.2f}  Confidence={best.mapping_confidence:.2f}"
            if show_totals else ""
        )
    )
    return best.cloud, best.cloud_region, best


def _maybe_echo_carbon_schedule(
    reg: Registry,
    watt_time: WattTimeClient,
    job: JobSpec,
    region: str,
    max_delay: str,
) -> None:
    max_delay_hours = parse_duration_hours(max_delay)
    if max_delay_hours <= 0:
        return
    try:
        chosen_entry = reg.get_entry("aws", region)
        if chosen_entry is None or not chosen_entry.wt_regions:
            return
        horizon = math.ceil(max_delay_hours + job.duration_hours)
        forecast = watt_time.get_forecast(
            chosen_entry.wt_regions[0][0],
            horizon_hours=horizon,
        )
        pts = forecast.get("data", [])
        if not pts:
            return
        sched = pick_lowest_carbon_start(pts, job.duration_hours, max_delay_hours)
        if sched.delay_hours < 0.01:
            typer.echo("Schedule: run now (already the lowest-carbon window).")
        else:
            typer.echo(
                f"Schedule: wait {sched.delay_hours:.1f}h "
                f"(start {sched.start_utc:%H:%M} UTC) -> "
                f"-{sched.moer_reduction_pct:.1f}% carbon vs running now."
            )
    except Exception as e:
        typer.echo(f"Warning: could not compute schedule: {e}", err=True)


@dataclass(frozen=True)
class LaunchOptions:
    """Options for ``run_launch`` shared by the ``run`` and ``train`` commands.

    Frozen: values resolved during a launch (spot mode, managed mode) live on
    ``_LaunchContext``, never mutated back into these caller-supplied options.
    """

    dry_run: bool = False
    no_exec: bool = False
    skip_preflight: bool = False
    managed: bool = False
    yes: bool = False
    max_cost_premium: float = 0.20
    registry_path: Path | None = None
    gpu_util: float | None = None
    nvidia_smi: bool = False
    use_spot: bool = True
    max_delay: str = "0h"
    db_path: Path | None = None
    checkpoint: bool = True
    checkpoint_bucket: str | None = None
    checkpoint_interval: int = 500
    script_path: Path | None = None
    live_pricing: bool = False
    static_pricing: bool = False
    finish_by: datetime | None = None
    carbon_budget_kg: float | None = None
    carbon_price: float | None = None
    validate_sky: bool = False
    sky_smoke: bool = False
    poll_seconds: float = 60.0
    idle_tick_hours: float = 1.0
    clock: Clock | None = None
    sleep: Sleep | None = None
    probe_before_plan: bool = False


@dataclass
class _LaunchContext:
    """Mutable state threaded through the ``run_launch`` phases.

    ``options`` stays frozen; values resolved during the launch (spot mode,
    managed mode, chosen region) are written here instead.
    """

    yaml_path: Path
    options: LaunchOptions
    db_path: Path
    job: JobSpec
    config: Config
    watt_time: WattTimeClient
    registry: Registry
    estimates: list[EstimateResult]
    effective_finish_by: datetime | None
    effective_carbon_budget: float | None
    effective_carbon_price: float
    cloud: str = "aws"
    region: str = ""
    best: EstimateResult | None = None
    use_spot: bool = True
    managed: bool = False
    spot_history: dict[str, list[SpotObservation]] = field(default_factory=dict)
    advisor_bands: dict[str, int] | None = None
    plan_constraints: PlanConstraints | None = None
    region_inputs: list[RegionPlanInput] | None = None
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    spot_instance_type: str = ""
    ordinary_spot_regions: list[str] = field(default_factory=list)
    ckpt_patch: CheckpointYamlPatch | None = None
    patched: str = ""
    sky_cwd: Path | None = None

    def _patched_yaml_for_launch(self, region: str, spot: bool) -> str:
        """SkyPilot YAML for one dynamic-loop launch in ``region``."""
        return build_patched_yaml_text(
            self.yaml_path,
            self.cloud,
            region,
            use_spot=spot,
            ckpt_patch=self.ckpt_patch,
            force_on_demand=not spot,
        )


def _explicit_aws_region(yaml_path: Path) -> str | None:
    resources = (yaml.safe_load(yaml_path.read_text()) or {}).get("resources") or {}
    if not isinstance(resources, dict) or {"ordered", "any_of"} & resources.keys():
        typer.echo("Error: CarbonSight requires one SkyPilot resources mapping without ordered or any_of.", err=True)
        raise typer.Exit(1)

    infra = resources.get("infra")
    parts = infra.split("/") if isinstance(infra, str) else []
    cloud = resources.get("cloud")
    if (
        cloud not in (None, "", "aws", "*")
        or (infra is not None and (not parts or parts[0] not in ("aws", "*")))
        or len(parts) > 3
    ):
        typer.echo("Error: CarbonSight launch supports AWS infrastructure only.", err=True)
        raise typer.Exit(1)
    if resources.get("zone") not in (None, "", "*") or (
        len(parts) == 3 and parts[2] not in ("", "*")
    ):
        typer.echo("Error: CarbonSight launch supports region pins only. Remove the availability-zone pin.", err=True)
        raise typer.Exit(1)

    legacy_region = resources.get("region")
    infra_region = parts[1] if len(parts) > 1 else None
    regions = [region for region in (legacy_region, infra_region) if region not in (None, "", "*")]
    if any(not isinstance(region, str) or "*" in region for region in regions) or (
        len(regions) == 2 and regions[0] != regions[1]
    ):
        typer.echo("Error: Specify one exact, consistent AWS region in the SkyPilot resources.", err=True)
        raise typer.Exit(1)
    return next(iter(regions), None)


def _prepare_launch_context(yaml_path: Path, options: LaunchOptions) -> _LaunchContext:
    """Validate inputs, load the job and registry, and collect region estimates."""
    if options.poll_seconds <= 0 or options.idle_tick_hours <= 0:
        typer.echo("Error: --poll-seconds and --idle-tick-hours must be positive.", err=True)
        raise typer.Exit(1)

    ensure_job_inputs(yaml_path, options.gpu_util)
    explicit_region = _explicit_aws_region(yaml_path)

    job = load_job_spec(
        yaml_path, gpu_util=options.gpu_util, nvidia_smi=options.nvidia_smi
    )
    carbonsight_block = carbonsight_block_from_yaml(yaml_path)
    effective_finish_by = resolve_finish_by(
        options.finish_by, yaml_path, carbonsight_block=carbonsight_block,
    )
    if not job.has_duration_estimate and (effective_finish_by is not None or parse_duration_hours(options.max_delay) > 0):
        typer.echo("Error: deadline or delayed-start planning requires an explicit estimated duration.", err=True)
        raise typer.Exit(1)
    reg = load_registry(resolve_registry_file(options.registry_path))

    config = load_config(
        live_pricing=options.live_pricing, static_pricing=options.static_pricing
    )
    if not config.watttime_username or not config.watttime_password:
        typer.echo("Set WATTTIME_USERNAME and WATTTIME_PASSWORD.", err=True)
        raise typer.Exit(1)

    watt_time = WattTimeClient(config)
    quota_checker = QuotaChecker() if not options.skip_preflight else None
    availability_checker = InstanceAvailabilityChecker(config) if not options.skip_preflight else None
    enabled_regions_provider = EnabledRegionsProvider(config) if not options.skip_preflight else None
    ranking = AwsRegionRankingService(
        reg,
        watt_time,
        quota_checker=quota_checker,
        availability_checker=availability_checker,
        enabled_regions_provider=enabled_regions_provider,
    )

    def _skip(region_code: str, reason: str) -> None:
        typer.echo(f"  Skipping {region_code}: {reason}", err=True)

    def _estimate_warn(region_code: str, err: BaseException) -> None:
        typer.echo(f"  Warning {region_code}: {err}", err=True)

    estimates = ranking.collect_estimates(
        job,
        use_spot=options.use_spot,
        on_region_skip=_skip,
        on_estimate_error=_estimate_warn,
    )
    if explicit_region is not None:
        estimates = [row for row in estimates if row.cloud_region == explicit_region]
        if not estimates:
            typer.echo(f"No eligible estimate for the pinned AWS region {explicit_region}.", err=True)
            raise typer.Exit(1)

    if not estimates:
        typer.echo(
            "No regions available after enabled-region, quota, availability, and WattTime checks.",
            err=True,
        )
        raise typer.Exit(1)

    effective_carbon_budget = resolve_carbon_budget_kg(
        options.carbon_budget_kg, yaml_path, carbonsight_block=carbonsight_block,
    )
    effective_carbon_price = resolve_carbon_price(
        options.carbon_price, yaml_path, carbonsight_block=carbonsight_block,
    )

    gpu_spec = aws_gpu_instance_spec(job.gpu_type)

    return _LaunchContext(
        yaml_path=yaml_path,
        options=options,
        db_path=_resolve_db_path(options.db_path),
        job=job,
        config=config,
        watt_time=watt_time,
        registry=reg,
        estimates=estimates,
        effective_finish_by=effective_finish_by,
        effective_carbon_budget=effective_carbon_budget,
        effective_carbon_price=effective_carbon_price,
        use_spot=options.use_spot,
        managed=options.managed,
        spot_instance_type=gpu_spec.instance_type if gpu_spec else "",
    )


def _select_region(ctx: _LaunchContext) -> None:
    """Pick the launch region (dynamic plan with a deadline, else static ranking)."""
    options = ctx.options
    unavailable = aws_job_estimate_unavailable(ctx.job)
    if unavailable:
        typer.echo(f"Job cost and carbon totals unavailable: {unavailable}.", err=True)
        if ctx.effective_carbon_budget is not None:
            typer.echo("Cannot enforce a carbon budget for this resource shape.", err=True)
            raise typer.Exit(1)
    if ctx.effective_finish_by is not None:
        _echo_finish_by_source(ctx.effective_finish_by, options.finish_by)
        plan_constraints, region_inputs = _build_dynamic_plan_inputs(
            ctx.registry,
            ctx.watt_time,
            ctx.job,
            ctx.estimates,
            now_utc=datetime.now(UTC),
            effective_finish_by=ctx.effective_finish_by,
            effective_carbon_budget=ctx.effective_carbon_budget,
            effective_carbon_price=ctx.effective_carbon_price,
            max_cost_premium=options.max_cost_premium,
        )
        plan_constraints = replace(plan_constraints, allow_spot=options.use_spot)
        ctx.plan_constraints = plan_constraints
        ctx.region_inputs = region_inputs
        candidate_regions = [r.cloud_region for r in region_inputs]
        ctx.spot_history = _load_spot_history(
            ctx.db_path, candidate_regions, ctx.spot_instance_type,
        )
        ctx.advisor_bands = _load_advisor_bands(ctx.spot_instance_type, candidate_regions)
        # Real AWS probes only when this run will actually launch (not dry-run/validate/smoke).
        launching = not (
            options.dry_run or options.no_exec or options.validate_sky or options.sky_smoke
        )
        prober: Prober | None = None
        if launching and not unavailable and options.use_spot and options.probe_before_plan:
            prober = _make_prober(ctx.config, ctx.job.gpu_type, ctx.spot_instance_type)
        if prober is not None:
            _probe_before_plan(
                prober,
                candidate_regions,
                ctx.spot_history,
                store_path=ctx.db_path,
                instance_type=ctx.spot_instance_type,
                advisor_bands=ctx.advisor_bands,
                now=datetime.now(UTC),
            )
        region, use_spot, best, _dyn = _pick_region_with_dynamic_plan(
            ctx.job,
            ctx.estimates,
            plan_constraints,
            region_inputs,
            effective_finish_by=ctx.effective_finish_by,
            observations=ctx.spot_history,
            lifetime_bucket_hours=DEFAULT_BUCKET_HOURS,
            advisor_bands=ctx.advisor_bands,
        )
        ctx.region = region
        ctx.use_spot = use_spot
        ctx.best = best
    else:
        if ctx.use_spot and not options.sky_smoke and len(ctx.estimates) > 1:
            preview = options.dry_run or options.no_exec or options.validate_sky
            ctx.ordinary_spot_regions = _ordered_spot_regions(ctx, fetch_scores=not preview)[
                :MAX_ORDINARY_SPOT_REGIONS
            ]
        cloud, region, best = _pick_static_region(
            ctx.estimates,
            options.max_cost_premium,
            preferred_region=next(iter(ctx.ordinary_spot_regions), None),
            show_totals=unavailable is None,
        )
        ctx.cloud = cloud
        ctx.region = region
        ctx.best = best
        if not unavailable:
            _maybe_echo_carbon_schedule(
                ctx.registry, ctx.watt_time, ctx.job, region, options.max_delay
            )


def _record_run(ctx: _LaunchContext) -> None:
    """Record the pre-launch estimate in the run ledger (before any launch mode)."""
    if aws_job_estimate_unavailable(ctx.job):
        return
    if not ctx.job.has_duration_estimate:
        typer.echo("Runtime unknown: skipping job-total ledger estimates.", err=True)
        return
    best = ctx.best
    assert best is not None  # set by _select_region
    job = ctx.job
    baseline_cost = estimate_cost_usd(
        job.gpu_type, job.gpu_count, job.duration_hours, BASELINE_REGION, use_spot=ctx.use_spot,
    )
    baseline_est = next(
        (e for e in ctx.estimates if e.cloud_region == BASELINE_REGION),
        None,
    )
    baseline_co2 = baseline_est.expected_co2_kg_mean if baseline_est else best.expected_co2_kg_mean

    rec = RunRecord(
        run_id=ctx.run_id,
        created_utc=datetime.now(UTC),
        cloud_region=ctx.region,
        gpu_type=job.gpu_type,
        gpu_count=job.gpu_count,
        duration_hours=job.duration_hours,
        use_spot=ctx.use_spot,
        baseline_region=BASELINE_REGION,
        estimated_co2_kg=best.expected_co2_kg_mean,
        baseline_co2_kg=baseline_co2,
        estimated_cost_usd=best.expected_cost_usd,
        baseline_cost_usd=baseline_cost,
    )
    RunLedger(ctx.db_path).record(rec)


def _build_checkpoint_patch(ctx: _LaunchContext) -> None:
    """Build the checkpoint YAML patch (if enabled) and resolve managed mode."""
    options = ctx.options
    if not options.checkpoint:
        return
    yaml_path = ctx.yaml_path
    raw = yaml.safe_load(yaml_path.read_text()) or {}
    script_source = ""
    if options.script_path and options.script_path.is_file():
        script_source = options.script_path.read_text()
    else:
        extracted = extract_script_path_from_run_command(raw.get("run", ""))
        if extracted:
            candidate = yaml_path.parent / extracted
            if not candidate.is_file():
                candidate = Path.cwd() / extracted
            if candidate.is_file():
                script_source = candidate.read_text()

    framework = detect_framework(script_source) if script_source else Framework.UNKNOWN
    task_name = raw.get("name", "carbonsight-job")
    original_run = raw.get("run", "").strip()

    ckpt_cfg = build_checkpoint_config(
        task_name, framework,
        save_interval_steps=options.checkpoint_interval,
        bucket_uri=options.checkpoint_bucket,
    )
    ctx.ckpt_patch = build_checkpoint_yaml_patch(ckpt_cfg, original_run, shim_local_path())

    # The dynamic loop owns recovery (unmanaged launches), so managed only applies to static runs.
    if ctx.use_spot and not ctx.managed and ctx.effective_finish_by is None:
        ctx.managed = True
        typer.echo("Auto-enabling --managed for spot + checkpoint resilience.")

    typer.echo(
        f"Checkpoint: framework={framework.value}, "
        f"storage={ckpt_cfg.storage_name or options.checkpoint_bucket}"
    )


def _ordered_spot_regions(
    ctx: _LaunchContext, eligible_regions: set[str] | None = None, *, fetch_scores: bool = True
) -> list[str]:
    visible, _, _ = AwsRegionRankingService.rank_greenest_first_then_cost_ceiling(
        ctx.estimates, ctx.options.max_cost_premium
    )
    if eligible_regions is not None:
        visible = [row for row in visible if row.cloud_region in eligible_regions]
    if fetch_scores and len(visible) > 1:
        spec = yaml.safe_load(ctx.yaml_path.read_text())
        resources = spec.get("resources") or {}
        instance_type = resources.get("instance_type") if isinstance(resources, dict) else None
        if isinstance(instance_type, str) and instance_type:
            scores = get_spot_placement_scores(
                instance_type, spec.get("num_nodes", 1), [row.cloud_region for row in visible]
            )
            visible.sort(key=lambda row: (row.expected_co2_kg_mean, -scores.get(row.cloud_region, 0)))
    return [row.cloud_region for row in visible]


def _execute_deadline_launch(ctx: _LaunchContext) -> None:
    """Deadline path: monitored event loop (launch, poll, relaunch after preemption)."""
    options = ctx.options
    assert ctx.plan_constraints is not None and ctx.region_inputs is not None
    runner = SkyRunner(
        ctx._patched_yaml_for_launch,
        cwd=ctx.sky_cwd,
        run_id=ctx.run_id,
        yes=options.yes,
    )
    observation_store: SpotObservationStore | None = None
    try:
        if ctx.spot_instance_type:
            try:
                observation_store = SpotObservationStore(ctx.db_path)
            except (sqlite3.Error, OSError) as err:
                typer.echo(
                    f"Warning: spot history not persisted ({err}).", err=True,
                )

        def _persist_observation(obs_region: str, obs: SpotObservation) -> None:
            if observation_store is None:
                return
            try:
                observation_store.add(
                    StoredObservation(
                        observed_utc=obs.time_utc,
                        region=obs_region,
                        instance_type=ctx.spot_instance_type,
                        available=obs.available,
                        source=obs.source,
                        run_id=ctx.run_id,
                        advisor_band=(ctx.advisor_bands or {}).get(obs_region),
                    )
                )
            except sqlite3.Error as err:
                typer.echo(f"Warning: could not persist spot observation ({err}).", err=True)

        spot_regions = (
            _ordered_spot_regions(ctx, {region.cloud_region for region in ctx.region_inputs})
            if options.use_spot else None
        )
        loop_exit_code = _execute_dynamic_run(
            ctx.job,
            ctx.plan_constraints,
            ctx.region_inputs,
            runner,
            ctx.watt_time,
            poll_seconds=options.poll_seconds,
            idle_tick_hours=options.idle_tick_hours,
            clock=options.clock or (lambda: datetime.now(UTC)),
            sleep=options.sleep or time.sleep,
            observations=ctx.spot_history,
            on_observation=_persist_observation,
            spot_regions=spot_regions,
            advisor_bands=ctx.advisor_bands,
        )
    finally:
        if observation_store is not None:
            observation_store.close()
    if loop_exit_code != 0:
        raise typer.Exit(loop_exit_code)


def _dispatch_launch(ctx: _LaunchContext) -> None:
    """Patch the YAML and run the selected launch mode (or a non-launch exit)."""
    options = ctx.options
    best = ctx.best
    assert best is not None  # set by _select_region
    patched = build_patched_yaml_text(
        ctx.yaml_path, ctx.cloud, ctx.region, use_spot=ctx.use_spot, ckpt_patch=ctx.ckpt_patch,
        force_on_demand=not options.use_spot,
    )
    ordered_regions = ctx.ordinary_spot_regions
    if len(ordered_regions) > 1:
        data = yaml.safe_load(patched)
        data["resources"].pop("infra")
        data["resources"]["ordered"] = [
            {"infra": f"{ctx.cloud}/{region}"} for region in ordered_regions
        ]
        patched = yaml.safe_dump(data, sort_keys=False)
    ctx.patched = patched
    sky_cwd = ctx.yaml_path.parent.resolve()
    ctx.sky_cwd = sky_cwd

    if options.dry_run:
        typer.echo("\n--- Patched YAML for SkyPilot (dry run) ---")
        typer.echo(patched)
        return

    if options.no_exec:
        typer.echo("\n--- Patched YAML for SkyPilot (--no-exec) ---")
        typer.echo(patched)
        typer.echo("Skipping launch (--no-exec).")
        return

    if options.validate_sky:
        _require_sky_cli()
        typer.echo("\nValidating patched YAML with SkyPilot (`sky launch --dryrun`)...")
        exit_code = launch_skypilot_with_patched_yaml(
            patched, managed=ctx.managed, yes=True, dryrun=True, cwd=sky_cwd,
        )
        if exit_code == 0:
            typer.echo("SkyPilot accepted the patched YAML.")
        raise typer.Exit(exit_code)

    if options.sky_smoke:
        _require_sky_cli()
        smoke_data = yaml.safe_load(patched) or {}
        smoke_data["run"] = "echo 'carbonsight sky-smoke ok'\n"
        smoke_data.pop("file_mounts", None)
        smoke_data.pop("envs", None)
        setup = smoke_data.get("setup")
        if isinstance(setup, str) and "/ckpt" in setup:
            smoke_data["setup"] = "echo 'carbonsight sky-smoke setup'\n"
        smoke_yaml = yaml.dump(smoke_data, default_flow_style=False, sort_keys=False)
        typer.echo("\nSky smoke test: minimal job with `sky launch --down` (auto teardown)...")
        exit_code = launch_skypilot_with_patched_yaml(
            smoke_yaml, managed=False, yes=True, down=True, cwd=sky_cwd,
        )
        raise typer.Exit(exit_code)

    _require_sky_cli()

    if ctx.effective_finish_by is not None:
        _execute_deadline_launch(ctx)
        return

    start_time = datetime.now(UTC)
    exit_code = launch_skypilot_with_patched_yaml(
        patched, managed=ctx.managed, yes=options.yes, cwd=sky_cwd,
    )
    if exit_code != 0:
        raise typer.Exit(exit_code)

    if len(ordered_regions) > 1:
        typer.echo("Actual IT CO₂ estimate unavailable: SkyPilot launch region is unknown.")
        return

    if aws_job_estimate_unavailable(ctx.job):
        return

    end_time = datetime.now(UTC)
    try:
        actual = JobCarbonEstimator(ctx.watt_time).compute_actual_run(
            job=ctx.job,
            cloud=ctx.cloud,
            cloud_region=ctx.region,
            watttime_regions=best.watttime_regions,
            actual_start=start_time,
            actual_end=end_time,
            estimated_co2_kg=best.expected_co2_kg_mean if ctx.job.has_duration_estimate else 0.0,
        )
        comparison = (
            f" | vs estimate: {actual.co2_savings_vs_estimate_pct:+.1f}%"
            if ctx.job.has_duration_estimate else ""
        )
        typer.echo(
            f"\nActual IT CO₂ estimate: {actual.actual_co2_kg:.3f}kg | "
            f"Duration: {actual.actual_duration_hours:.1f}h | "
            f"Cost: ${actual.actual_cost_usd:.2f}{comparison}"
        )
    except (ValueError, WattTimeError) as e:
        typer.echo(f"\nWarning: could not compute actual CO₂: {e}", err=True)


def run_launch(yaml_path: Path, options: LaunchOptions) -> None:
    """Shared implementation for ``run`` and ``train``.

    With a finish-by deadline the launch is an event loop (``_execute_dynamic_run``); ``clock``
    and ``sleep`` default to wall-clock time and are injectable for tests.
    """
    ctx = _prepare_launch_context(yaml_path, options)
    _select_region(ctx)
    _record_run(ctx)
    _build_checkpoint_patch(ctx)
    _dispatch_launch(ctx)

def run_cmd(
    yaml_path: Path = typer.Argument(..., help="Path to SkyPilot-style job YAML"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print patched YAML only, do not launch"),
    no_exec: bool = typer.Option(False, "--no-exec", help="Pick region and patch YAML but skip launch"),
    skip_preflight: bool = typer.Option(
        False,
        "--skip-preflight",
        help="Skip AWS preflight (enabled regions, GPU quota, instance offerings)",
    ),
    managed: bool = typer.Option(False, "--managed", help="Use sky jobs launch (managed spot) instead of sky launch"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Pass --yes to SkyPilot (skip confirmation prompt)"),
    max_cost_premium: float = typer.Option(
        0.20, "--max-cost-premium",
        help="Max extra cost vs cheapest region (0.20 = up to 20%% more). Greener region wins within budget.",
    ),
    registry_path: Path | None = typer.Option(None, "--registry", help="Override path to registry JSON"),
    gpu_util: float | None = typer.Option(
        None,
        "--gpu-util",
        help="Observed GPU utilization in [0, 1] for the power model.",
    ),
    nvidia_smi: bool = typer.Option(
        False,
        "--nvidia-smi",
        help="Sample GPU utilization from nvidia-smi on this machine (overrides YAML when successful).",
    ),
    spot: bool = typer.Option(
        True,
        "--spot/--no-spot",
        help="Use spot instances for cost estimates and YAML patch (default: on).",
    ),
    max_delay: str = typer.Option(
        "0h",
        "--max-delay",
        help="Max hours to delay start for greener carbon (e.g. 6h). 0h = run immediately.",
    ),
    db_path: Path | None = typer.Option(
        None, "--db", help="SQLite DB path for run tracking (default: ~/.carbonsight/runs.db).",
    ),
    checkpoint: bool = typer.Option(
        True,
        "--checkpoint/--no-checkpoint",
        help="Enable checkpoint resilience for spot training (default: on).",
    ),
    checkpoint_bucket: str | None = typer.Option(
        None,
        "--checkpoint-bucket",
        help="S3 bucket URI for checkpoint storage (default: auto-managed SkyPilot Storage).",
    ),
    checkpoint_interval: int = typer.Option(
        500,
        "--checkpoint-interval",
        help="Save checkpoint every N training steps.",
    ),
    live_pricing: bool = typer.Option(
        False,
        "--live-pricing",
        help="Use live AWS EC2 spot prices for cost estimates (when --spot).",
    ),
    static_pricing: bool = typer.Option(
        False,
        "--static-pricing",
        help="Force static cost tables instead of live AWS pricing.",
    ),
    finish_by: str | None = typer.Option(
        None,
        "--finish-by",
        help="ISO-8601 finish-by deadline (enables dynamic planner). When omitted, uses YAML carbonsight.finish_by.",
    ),
    carbon_budget: float | None = typer.Option(
        None,
        "--carbon-budget",
        help="Hard carbon budget in kg CO2 for dynamic planning. When omitted, uses YAML carbonsight.carbon_budget_kg.",
    ),
    carbon_price: float | None = typer.Option(
        None,
        "--carbon-price",
        help="Shadow price in USD per kg CO2 for dynamic utility scoring. When omitted, uses YAML carbonsight.carbon_price.",
    ),
    validate_sky: bool = typer.Option(
        False,
        "--validate-sky",
        help="After patching, run `sky launch --dryrun` to verify SkyPilot accepts the YAML.",
    ),
    sky_smoke: bool = typer.Option(
        False,
        "--sky-smoke",
        help="Launch a minimal echo job via SkyPilot with `--down` (provisions briefly, then tears down).",
    ),
    poll_seconds: float = typer.Option(
        60.0,
        "--poll-seconds",
        help="With a finish-by deadline: seconds between SkyPilot job status checks.",
    ),
    idle_tick_hours: float = typer.Option(
        1.0,
        "--idle-tick-hours",
        help="With a finish-by deadline: hours to wait between decisions while waiting for a better launch window.",
    ),
    probe_before_plan: bool = typer.Option(
        False,
        "--probe/--no-probe",
        help=(
            "Opt in before a Spot-enabled deadline launch: launch one spot instance per "
            "candidate region and terminate it immediately. Results feed the lifetime prior. "
            "COST: successful probes bill real GPU instances and need vCPU quota."
        ),
    ),
) -> None:
    """Pick the greenest affordable region, patch YAML, and launch via SkyPilot."""
    parsed_finish_by = parse_finish_by(finish_by) if finish_by else None
    run_launch(
        yaml_path,
        LaunchOptions(
            dry_run=dry_run,
            no_exec=no_exec,
            skip_preflight=skip_preflight,
            managed=managed,
            yes=yes,
            max_cost_premium=max_cost_premium,
            registry_path=registry_path,
            gpu_util=gpu_util,
            nvidia_smi=nvidia_smi,
            use_spot=spot,
            max_delay=max_delay,
            db_path=db_path,
            checkpoint=checkpoint,
            checkpoint_bucket=checkpoint_bucket,
            checkpoint_interval=checkpoint_interval,
            live_pricing=live_pricing,
            static_pricing=static_pricing,
            finish_by=parsed_finish_by,
            carbon_budget_kg=carbon_budget,
            carbon_price=carbon_price,
            validate_sky=validate_sky,
            sky_smoke=sky_smoke,
            poll_seconds=poll_seconds,
            idle_tick_hours=idle_tick_hours,
            probe_before_plan=probe_before_plan,
        ),
    )
