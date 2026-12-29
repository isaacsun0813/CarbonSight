"""carbonsight run train.yaml [--dry-run] [--no-exec] [--managed] [--max-cost-premium N]"""

import codecs
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path

import typer
import yaml
from carbonsight_core.checkpoint import DEFAULT_SAVE_INTERVAL, Checkpoint, parse_bucket
from carbonsight_core.cloud.aws.availability import InstanceAvailabilityChecker
from carbonsight_core.cloud.aws.base import HAS_BOTO
from carbonsight_core.cloud.aws.enabled_regions import EnabledRegionsProvider
from carbonsight_core.cloud.aws.gpu_catalog import (
    aws_instance_for_job,
    aws_job_estimate_unavailable,
)
from carbonsight_core.cloud.aws.prices import PriceTable
from carbonsight_core.cloud.aws.probe import CAPACITY_ERROR_CODES, ProbeResult, SpotLaunchProbe
from carbonsight_core.cloud.aws.quota import QuotaChecker
from carbonsight_core.cloud.aws.s3_data import LastSave, S3DataReader
from carbonsight_core.cloud.aws.spot_advisor import SpotAdvisorError, fetch_advisor_bands
from carbonsight_core.cloud.aws.spot_placement import get_spot_placement_scores
from carbonsight_core.config import Config
from carbonsight_core.estimator.carbon_model import (
    OBSERVED_EXECUTION_SEGMENTS,
    OBSERVED_TASK_WINDOW,
    JobCarbonEstimator,
    ObservedSegment,
    ObservedTotals,
    observed_duration_hours,
)
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.heuristics.reclaim import UNSAVED_WORK_HOURS
from carbonsight_core.hosted import NoForecasts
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
from carbonsight_core.planning.utility import move_hours
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.scheduler import pick_lowest_carbon_start
from carbonsight_core.spot_history import SpotObservationStore, StoredObservation
from carbonsight_core.tracking import RunLedger
from carbonsight_core.watttime import MAX_FORECAST_HOURS, WattTimeClient, WattTimeError

from carbonsight_cli.commands.job_setup import (
    build_ranking_service,
    carbonsight_block_from_task,
    forecast_window_line,
    load_config,
    load_job_spec,
    load_prices,
    load_registry,
    parse_duration_hours,
    parse_finish_by,
    premium_is_explicit,
    rank_or_exit,
    resolve_carbon_budget_kg,
    resolve_finish_by,
    resolve_job_data,
    resolve_preferences,
    resolve_registry_file,
    strip_carbonsight_only_yaml_keys,
    uses_hosted_rankings,
)
from carbonsight_cli.setup_checks import LAUNCH_INSTALL

MAX_ORDINARY_SPOT_REGIONS = 5


def _echo_dynamic_plan(
    dyn: DynamicPlanResult, *, title: str = "Dynamic plan (advisory simulation)", show_totals: bool = True,
) -> None:
    """Print concise dynamic plan trajectory using deterministic expected IT power."""
    typer.echo(f"\n{title}:")
    typer.echo(f"  Deadline met: {dyn.deadline_met}")
    if show_totals:
        carbon = f"{dyn.total_carbon_kg:.2f}kg" if dyn.forecast_coverage_complete else "unavailable"
        typer.echo(f"  Cost: ${dyn.total_cost_usd:.2f}  IT carbon (planner): {carbon}")
        if not dyn.carbon_budget_met:
            typer.echo("  Carbon budget not met")
    if dyn.initial_launch:
        typer.echo(
            f"  Initial launch: {dyn.initial_launch.region} "
            f"({dyn.initial_launch.mode.value})"
        )
    fallback = next((e for e in dyn.events if e.event_type is DynamicEventType.SAFETY_NET), None)
    if fallback:
        typer.echo(f"  Why on-demand: {fallback.notes}")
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
    return build_patched_yaml_text(
        yaml_path, cloud, region, use_spot=use_spot, force_on_demand=force_on_demand,
    )


def _require_sky_cli() -> None:
    if shutil.which("sky") is None or subprocess.run(["sky", "--version"], capture_output=True).returncode != 0:
        typer.echo(
            f"SkyPilot not found. Install it with: {LAUNCH_INSTALL}",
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

    ``detach`` returns after submission for either launch command. Cluster names and idle
    autostop apply to plain ``sky launch``.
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
        if detach:
            cmd.append("--detach-run")
        if not managed:
            if cluster_name:
                cmd.extend(["--cluster", cluster_name])
            if idle_minutes_to_autostop is not None:
                cmd.extend(["--idle-minutes-to-autostop", str(idle_minutes_to_autostop)])
        cmd.append(str(tmp_path))

        typer.echo(f"Running: {' '.join(cmd)}")
        if output_chunks is None:
            return subprocess.run(cmd, cwd=cwd).returncode

        def emit(text: str) -> None:
            output_chunks.append(text)
            typer.echo(text, nl=False)

        with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            assert process.stdout is not None
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            while chunk := process.stdout.read1(4096):
                emit(decoder.decode(chunk))
            emit(decoder.decode(b"", final=True))
            return process.wait()
    finally:
        tmp_path.unlink(missing_ok=True)


def build_patched_yaml_text(
    task: Path | dict,
    cloud: str,
    region: str,
    *,
    use_spot: bool = False,
    checkpoint: Checkpoint | None = None,
    force_on_demand: bool = False,
) -> str:
    """SkyPilot-ready YAML text for one launch: cloud/region, spot flag, optional checkpointing."""
    data = dict(task) if isinstance(task, dict) else (yaml.safe_load(task.read_text()) or {})
    data["resources"] = dict(data.get("resources") or {})
    _apply_cloud_region_to_resources(
        data["resources"], cloud, region, use_spot=use_spot, force_on_demand=force_on_demand,
    )
    if checkpoint is not None:
        data = checkpoint.apply(data)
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

AUTOSTOP_IDLE_MINUTES = 10


class SkyStatus(StrEnum):
    """What the dynamic loop sees for the launched job."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PREEMPTED = "preempted"
    FAILED = "failed"
    CANCELLED = "cancelled"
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
    "FAILED_PRECHECKS": SkyStatus.FAILED,
    "FAILED_NO_RESOURCE": SkyStatus.FAILED,
    "FAILED_CONTROLLER": SkyStatus.FAILED,
    "CANCELLED": SkyStatus.CANCELLED,
    "PREEMPTED": SkyStatus.PREEMPTED,
}


def _sky_cluster_absent(text: str, cluster_name: str) -> bool:
    absent_messages = {f"Cluster {cluster_name!r} not found.", "No existing clusters."}
    return bool(absent_messages.intersection(text.splitlines()))


@dataclass(slots=True)
class SkyHandle:
    """One launched SkyPilot cluster."""

    cluster_name: str
    region: str
    mode: JobMode
    job_id: int | None = None


@dataclass(frozen=True, slots=True)
class SkyJobObservation:
    status: SkyStatus
    start: datetime | None
    end: datetime | None
    submitted_at: datetime | None = None


def _validate_task_interval(
    observation: SkyJobObservation,
    submitted_at: datetime,
    observed_at: datetime,
    known_start: datetime | None = None,
    *, require_start: bool = True,
) -> SkyJobObservation:
    earliest = max(submitted_at, observation.submitted_at or submitted_at)
    start = observation.start or known_start
    invalid_start = start is not None and (
        not earliest <= start <= observed_at or (known_start is not None and start != known_start)
    )
    end = observation.end
    if (
        invalid_start or end is None or not earliest <= end <= observed_at
        or (start is not None and end <= start)
        or observation.status in (SkyStatus.RUNNING, SkyStatus.UNKNOWN)
    ):
        end = None
    status = observation.status
    if status is SkyStatus.SUCCEEDED and (end is None or (require_start and start is None)):
        status = SkyStatus.UNKNOWN
    return SkyJobObservation(status, known_start if invalid_start else start, end, observation.submitted_at)


def _sky_job_timestamp(value: object) -> datetime | None:
    if type(value) not in (int, float) or value <= 0:
        return None
    try:
        return datetime.fromtimestamp(value, UTC)
    except (ValueError, OverflowError, OSError):
        return None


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
        run_fn: Callable[..., subprocess.CompletedProcess] | None = None,
        launch_fn: Callable[..., int] | None = None,
    ) -> None:
        self._yaml_for_launch = yaml_for_launch
        self._cwd = cwd
        self._run_id = run_id
        self._yes = yes
        self._idle_minutes = idle_minutes_to_autostop
        self._run_fn = run_fn or subprocess.run
        self._launch_fn = launch_fn or launch_skypilot_with_patched_yaml
        self.attempted_handle: SkyHandle | None = None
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
        self.attempted_handle = handle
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
                try:
                    status = self._run_fn(
                        ["sky", "status", "--refresh", handle.cluster_name],
                        capture_output=True, text=True, timeout=30,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise SkyLaunchUncertainError(handle) from exc
                if status.returncode == 0 and _sky_cluster_absent(status.stdout, handle.cluster_name):
                    self._yes = True
                    return None
            raise SkyLaunchUncertainError(handle)
        # The user confirmed the first launch; do not re-prompt on relaunches in an unattended loop.
        self._yes = True
        return handle

    def job(self, handle: SkyHandle, *, managed: bool = False) -> SkyJobObservation | None:
        if managed:
            records = self._json_output(["jobs", "queue", "--all", "--refresh", "--verbose", "--output", "json"])
            jobs = [
                row for row in records
                if isinstance(row, dict) and row.get("job_name") == handle.cluster_name
            ] if isinstance(records, list) else None
        else:
            records = self._json_output(["queue", "--output", "json", handle.cluster_name])
            jobs = records.get(handle.cluster_name) if isinstance(records, dict) else None
        if not isinstance(jobs, list) or not all(isinstance(job, dict) for job in jobs):
            return None
        if handle.job_id is not None:
            jobs = [job for job in jobs if job.get("job_id") == handle.job_id]
        if len(jobs) != 1 or type(jobs[0].get("job_id")) is not int or jobs[0]["job_id"] <= 0:
            return None
        job = jobs[0]
        status = job.get("status")
        submitted_at = _sky_job_timestamp(job.get("submitted_at"))
        if not isinstance(status, str) or status not in _SKY_JOB_TO_STATUS or submitted_at is None:
            return None
        handle.job_id = job["job_id"]
        start = (
            None if status in {"INIT", "PENDING", "SETTING_UP", "FAILED_SETUP"}
            else _sky_job_timestamp(job.get("start_at"))
        )
        if managed:
            handle.region = job.get("region") if str(job.get("cloud")).lower() == "aws" else ""
            if not isinstance(handle.region, str) or handle.region == "-":
                handle.region = ""
            if job.get("recovery_count") != 0:
                start = None
        end = _sky_job_timestamp(job.get("end_at"))
        return SkyJobObservation(_SKY_JOB_TO_STATUS[status], start, end, submitted_at)

    def poll(self, handle: SkyHandle) -> SkyJobObservation:
        """A missing queue can also mean the cluster autodowned after success."""
        return self.job(handle) or SkyJobObservation(SkyStatus.UNKNOWN, None, None)

    def _json_output(self, command: Sequence[str]) -> object:
        try:
            result = self._run_fn(
                ["sky", *command], capture_output=True, text=True, timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode == 0:
            for match in re.finditer(r"(?m)^[{\[]", result.stdout):
                try:
                    return json.loads(result.stdout[match.start():])
                except ValueError:
                    continue
        return None

    def teardown(self, handle: SkyHandle) -> None:
        """Best-effort ``sky down``; never raises."""
        try:
            result = self._run_fn(
                ["sky", "down", "--yes", handle.cluster_name], capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0:
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
        typer.echo(
            f"Warning: `sky down {handle.cluster_name}` failed. Check for a leftover cluster.",
            err=True,
        )


@dataclass(slots=True, kw_only=True)
class ExecutionResult:
    status: str = "unknown"
    exit_code: int = 1
    failed: str | None = None
    handle: SkyHandle | None = None
    interrupted: bool = False
    segments: list[ObservedSegment] = field(default_factory=list)
    totals: ObservedTotals = field(default_factory=ObservedTotals)
    duration_basis: str | None = None
    detail: str = ""


@dataclass(slots=True)
class DynamicLoopOutcome(ExecutionResult):
    state: JobRuntimeState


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


@contextmanager
def _spot_recorder(
    path: Path, instance_type: str, advisor_bands: Mapping[str, int] | None, run_id: str | None,
) -> Iterator[Callable[[str, SpotObservation], None]]:
    with ExitStack() as stack:
        store = None
        if instance_type:
            try:
                store = stack.enter_context(SpotObservationStore(path))
            except (sqlite3.Error, OSError) as err:
                typer.echo(f"Warning: spot history not persisted ({err}).", err=True)

        def record(region: str, obs: SpotObservation) -> None:
            if store is None:
                return
            try:
                store.add(StoredObservation(
                    observed_utc=obs.time_utc, region=region, instance_type=instance_type,
                    available=obs.available, source=obs.source, run_id=run_id,
                    advisor_band=(advisor_bands or {}).get(region),
                ))
            except sqlite3.Error as err:
                typer.echo(f"Warning: {obs.source} observation not persisted ({err}).", err=True)

        yield record


def _probe_before_plan(
    prober: Prober,
    regions: Sequence[str],
    history: dict[str, list[SpotObservation]],
    *,
    store_path: Path,
    instance_type: str,
    advisor_bands: Mapping[str, int] | None,
    now: datetime,
    run_id: str | None = None,
) -> None:
    """
    One AWS probe per region, run once just before planning.

    Results are appended to ``history`` (so the advisory simulation and the real loop both see
    them) and saved to the local store with the advisor band, like any other observation.
    """
    with _spot_recorder(store_path, instance_type, advisor_bands, run_id) as record:
        for region in regions:
            available = _probe_once(prober, region)
            if available is None:
                continue
            obs = SpotObservation(now, available, "probe")
            history.setdefault(region, []).append(obs)
            record(region, obs)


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
    return lambda probe_region: spot_probe.probe(probe_region, instance_type)


def _saved_hours(
    last_save: Callable[[], LastSave | None], *, before_hours: float, work_start: datetime, lost_at: datetime,
) -> float | None:
    """Progress held by the checkpoint folder after a reclaim; None when it cannot be read."""
    save = last_save()
    if save is None:
        typer.echo(
            f"Could not read the checkpoint folder; assuming {UNSAVED_WORK_HOURS * 60:g} minutes "
            "of work is lost."
        )
        return None
    worked = max((lost_at - work_start).total_seconds() / 3600.0, 0.0)
    since_start = 0.0 if save.time_utc is None else (save.time_utc - work_start).total_seconds() / 3600.0
    # Clamping also absorbs a small difference between S3's clock and this one.
    saved = min(max(since_start, 0.0), worked)
    if saved > 0:
        typer.echo(
            f"Last save {(worked - saved) * 60:.0f} min before the machine was lost; that work will be redone."
        )
    else:
        typer.echo("No save since this machine started working; all of that work will be redone.")
    return before_hours + saved


def _run_dynamic_loop(
    dyn: DynamicJob,
    state: JobRuntimeState,
    runner: SkyRunner,
    *,
    clock: Clock,
    sleep: Sleep,
    poll_seconds: float,
    idle_tick_hours: float,
    max_unknown_polls: int = 10,
    spot_regions: Sequence[str] | None = None,
    last_save: Callable[[], LastSave | None] | None = None,
) -> DynamicLoopOutcome:
    """
    Time-constrained loop that routes each iteration to the matching ``DynamicJob`` method.

    All scheduling decisions stay in ``DynamicJob``; this function only observes the clock and
    the cluster (via ``runner``) and performs the launch/teardown side effects.
    """
    deadline = dyn.constraints.deadline_utc
    out = DynamicLoopOutcome(state=state, status="deadline_expired")
    handle: SkyHandle | None = None
    seg_start: datetime | None = None
    submitted_at = state.now_utc
    segment_open = False
    unknown_polls = 0
    # Progress when the current cluster was launched, and when its work started.
    before_hours, work_start = state.progress_hours, state.now_utc
    failed_spot_regions: set[str] = set()

    def close_segment(observation: SkyJobObservation) -> None:
        assert handle is not None
        nonlocal segment_open
        out.segments.append((handle.region, handle.mode.value, observation.start or seg_start, observation.end))
        segment_open = False

    def wait(seconds: float) -> None:
        remaining = (deadline - clock()).total_seconds()
        if remaining > 0:
            sleep(min(seconds, remaining))

    try:
        while not dyn.completed:
            now = clock()
            at_cutoff = now >= deadline

            if handle is not None:
                poll_started_at_cutoff = at_cutoff
                try:
                    observation = runner.poll(handle)
                except OSError:
                    observation = SkyJobObservation(SkyStatus.UNKNOWN, None, None)
                now = clock()
                at_cutoff = now >= deadline
                observation = _validate_task_interval(observation, submitted_at, now, seg_start)
                status = observation.status
                if observation.start is not None:
                    seg_start = observation.start
                if at_cutoff and not poll_started_at_cutoff and status in (SkyStatus.RUNNING, SkyStatus.UNKNOWN):
                    continue
                if status is SkyStatus.UNKNOWN or (
                    status is SkyStatus.PREEMPTED and handle.mode is not JobMode.SPOT
                ):
                    unknown_polls += 1
                    if at_cutoff or unknown_polls > max_unknown_polls:
                        out.status = "unknown"
                        out.failed = f"could not read job status on {handle.cluster_name}"
                        break
                    wait(poll_seconds)
                    continue
                unknown_polls = 0
                if status in (SkyStatus.FAILED, SkyStatus.CANCELLED):
                    close_segment(observation)
                    seg_start = None
                    if status is SkyStatus.CANCELLED:
                        out.status = "interrupted"
                        out.failed = f"job cancelled on {handle.cluster_name}"
                    else:
                        out.status = "failed"
                        out.failed = f"job failed on {handle.cluster_name}"
                    break

                if status is SkyStatus.PREEMPTED:
                    close_segment(observation)
                    seg_start = None
                    runner.teardown(handle)
                    handle = None
                    saved = None
                    if last_save is not None and dyn.checkpointed:
                        saved = _saved_hours(
                            last_save, before_hours=before_hours, work_start=work_start, lost_at=now,
                        )
                    state = dyn.advance_work(
                        replace(state, now_utc=now), 0.0, preempted=True, saved_hours=saved,
                    )
                elif status is SkyStatus.SUCCEEDED:
                    finish = observation.end
                    assert finish is not None
                    if finish <= deadline:
                        out.status = "completed"
                    close_segment(observation)
                    seg_start = None
                    tick_hours = max((finish - state.now_utc).total_seconds() / 3600.0, 0.0)
                    try:
                        state = dyn.advance_work(state, tick_hours, completed=True)
                    except Exception as exc:
                        typer.echo(f"Warning: planner accounting unavailable: {exc}", err=True)
                    state = replace(state, now_utc=finish)
                    runner.teardown(handle)
                    handle = None
                    break
                else:
                    tick_end = min(now, deadline)
                    tick_hours = max((tick_end - state.now_utc).total_seconds() / 3600.0, 0.0)
                    state = dyn.advance_work(state, tick_hours)
                    if at_cutoff:
                        break
                wait(poll_seconds)
                continue

            if at_cutoff:
                break
            state = replace(state, now_utc=now)
            if spot_regions is None:
                decision = dyn.decide(state)
            else:
                remaining_regions = [r for r in spot_regions if r not in failed_spot_regions]
                decision = dyn.decide(state, spot_regions=remaining_regions)
            chosen = decision.chosen

            if chosen is None:
                tick_hours = idle_tick_hours
                if failed_spot_regions:
                    # Refusals do not last, so ask for those regions again soon.
                    failed_spot_regions.clear()
                    tick_hours = poll_seconds / 3600.0
                state = dyn.wait_tick(state, decision, tick_hours)
                wait((state.now_utc - now).total_seconds())
                continue

            now = clock()
            if now >= deadline:
                break
            submitted_at = now
            try:
                handle = runner.launch(chosen.region, chosen.mode)
            except KeyboardInterrupt:
                handle = runner.attempted_handle
                if handle is not None:
                    segment_open = True
                raise
            except OSError as exc:
                handle = runner.attempted_handle
                segment_open = handle is not None
                out.status = "unknown"
                out.failed = f"SkyPilot launch outcome unavailable: {exc}"
                break
            except SkyLaunchUncertainError as exc:
                out.status = "unknown"
                handle = exc.handle
                segment_open = True
                out.failed = str(exc)
                break
            provisioned_at = clock()
            if handle is None:
                if chosen.mode == JobMode.SPOT:
                    failed_spot_regions.add(chosen.region)
                    dyn.trackers[chosen.region].record_probe(
                        provisioned_at, available=False, source="launch"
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
                wait(poll_seconds)
                continue

            failed_spot_regions.clear()
            segment_open = True
            if decision.safety_net:
                state = dyn.fallback_to_ondemand(state, decision, run_to_completion=False)
            else:
                state = dyn.launch_instance(state, decision, provisioned_at=provisioned_at)
            # The job copies its data first, so that time is not progress. ``state.now_utc`` is
            # when work starts, and ticks before it count for nothing.
            copy_hours = move_hours(dyn.region_map[chosen.region])
            state = replace(state, now_utc=provisioned_at + timedelta(hours=copy_hours))
            before_hours, work_start = state.progress_hours, state.now_utc
            wait(poll_seconds)
    except KeyboardInterrupt:
        out.interrupted = True
        if out.status != "completed":
            out.status = "interrupted"

    if segment_open:
        close_segment(SkyJobObservation(SkyStatus.UNKNOWN, None, None))
    out.state = state
    out.handle = handle
    return out


def _echo_actual_totals(totals: ObservedTotals, *, basis: str) -> None:
    co2 = f"{totals.co2_kg:.3f}kg" if totals.co2_kg is not None else "unavailable"
    hours = f"{totals.duration_hours:.2f}h" if totals.duration_hours is not None else "unavailable"
    cost = f"${totals.cost_usd:.2f}" if totals.cost_usd is not None else "unavailable"
    typer.echo(f"\nActual IT CO₂ estimate: {co2} | {basis}: {hours} | Cost estimate: {cost}")


def _carbon_budget_problem(result: DynamicPlanResult, budget_kg: float) -> str:
    if not result.forecast_coverage_complete and result.total_carbon_kg <= budget_kg:
        return f"forecast does not cover the whole plan, so the {budget_kg:.2f}kg budget cannot be checked"
    return f"projected IT carbon exceeds the budget of {budget_kg:.2f}kg"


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
    prices: PriceTable | None = None,
    normal: RegionPlanInput | None = None,
    checkpointed: bool = False,
    last_save: Callable[[], LastSave | None] | None = None,
) -> DynamicLoopOutcome:
    t0 = clock()
    constraints = replace(constraints, now_utc=t0)
    dyn = DynamicJob(
        job,
        constraints,
        region_inputs,
        [],
        simulate_preemption=False,
        observations=observations,
        on_observation=on_observation,
        advisor_bands=advisor_bands,
        prices=prices,
        normal=normal,
        checkpointed=checkpointed,
    )
    state = dyn.make_initial_state()

    typer.echo(
        f"\nDynamic run: deadline {constraints.deadline_utc.isoformat()}, "
        f"polling every {poll_seconds:g}s, idle tick {idle_tick_hours:g}h."
    )
    _echo_lifetime_prior(observations, DEFAULT_BUCKET_HOURS, advisor_bands)
    outcome = _run_dynamic_loop(
        dyn,
        state,
        runner,
        clock=clock,
        sleep=sleep,
        poll_seconds=poll_seconds,
        idle_tick_hours=idle_tick_hours,
        spot_regions=spot_regions,
        last_save=last_save,
    )
    result = None
    if not outcome.interrupted and (outcome.status != "completed" or dyn.completed):
        try:
            result = dyn.finalize(outcome.state)
            _echo_dynamic_plan(
                result, title="Dynamic run (events; planner IT carbon is deterministic)",
                show_totals=aws_job_estimate_unavailable(job) is None,
            )
        except KeyboardInterrupt:
            outcome.interrupted = True
        except Exception as exc:
            typer.echo(f"Warning: planner summary unavailable: {exc}", err=True)
    if outcome.status == "completed" and not outcome.failed:
        outcome.exit_code = 0
    _estimate_execution(
        outcome, job, watt_time, {r.cloud_region: r.watttime_regions for r in region_inputs},
        basis=OBSERVED_EXECUTION_SEGMENTS, prices=prices,
    )
    _echo_cleanup(outcome.handle)
    if outcome.interrupted:
        typer.echo("Interrupted.", err=True)
        outcome.exit_code = 130
        return outcome
    if outcome.failed:
        typer.echo(f"Error: {outcome.failed}", err=True)
        return outcome
    if outcome.status != "completed":
        typer.echo("Error: finish-by deadline reached before the job finished.", err=True)
        return outcome
    if result is not None and not result.carbon_budget_met:
        typer.echo(
            f"Warning: {_carbon_budget_problem(result, constraints.carbon_budget_kg)}.", err=True,
        )
    return outcome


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
    max_cost_premium: float,
    normal_region: str | None = None,
) -> tuple[PlanConstraints, list[RegionPlanInput]]:
    """Constraints (deadline = finish-by) and per-region WattTime forecasts for dynamic planning."""
    if effective_finish_by <= now_utc:
        typer.echo("Error: finish-by must be in the future.", err=True)
        raise typer.Exit(1)

    allowed = frozenset(e.cloud_region for e in estimates)
    if normal_region:
        allowed |= {normal_region}
    constraints = PlanConstraints.from_finish_by(
        effective_finish_by,
        now_utc,
        carbon_budget_kg=effective_carbon_budget,
        max_cost_premium=max_cost_premium,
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
    prices: PriceTable | None = None,
    normal: RegionPlanInput | None = None,
    checkpointed: bool = False,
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
        prices=prices,
        normal=normal,
        checkpointed=checkpointed,
    )
    modeled = aws_job_estimate_unavailable(job) is None
    _echo_dynamic_plan(dyn, show_totals=modeled)
    if not dyn.deadline_met or dyn.initial_launch is None:
        typer.echo("Dynamic plan: no feasible launch before finish-by.", err=True)
        raise typer.Exit(1)
    if not dyn.carbon_budget_met:
        typer.echo(
            f"Dynamic plan: {_carbon_budget_problem(dyn, constraints.carbon_budget_kg)}.", err=True,
        )
        raise typer.Exit(1)

    region = dyn.initial_launch.region
    use_spot = dyn.initial_launch.mode == JobMode.SPOT
    best = next((e for e in estimates if e.cloud_region == region), None)
    if best is None:
        typer.echo(f"No estimate row for planned region {region}.", err=True)
        raise typer.Exit(1)

    plan_carbon = f"{dyn.total_carbon_kg:.2f}kg" if dyn.forecast_coverage_complete else "unavailable"
    ranking_carbon = f"{best.expected_co2_kg_mean:.2f}kg" if best.carbon_available else "unavailable"
    typer.echo(
        f"\nChosen (dynamic): aws/{region}  "
        f"mode={dyn.initial_launch.mode.value}  "
        f"finish-by={effective_finish_by.isoformat()}" + (
            f"  planner IT CO2={plan_carbon}  ranking IT CO2 mean={ranking_carbon}" if modeled else ""
        )
    )
    return region, use_spot, best, dyn


def _echo_normal_region(region: str, reason: str, *, compared: bool, use_spot: bool) -> None:
    line = f"Normal region: {region} ({reason})."
    if use_spot and compared:
        line += " Spot in dirtier regions is skipped."
    elif use_spot:
        line += " It has no forecast, so it cannot be compared; the greenest Spot region goes first."
    typer.echo(line)


def _pick_static_region(
    estimates: list[EstimateResult],
    *,
    preferred_region: str | None = None,
    show_totals: bool = True,
) -> tuple[str, str, EstimateResult]:
    """Return ``preferred_region``'s row, else the top-ranked one."""
    best = next((row for row in estimates if row.cloud_region == preferred_region), estimates[0])
    ranking_carbon = f"{best.expected_co2_kg_mean:.2f}kg" if best.carbon_available else "unknown"
    typer.echo(
        f"\nChosen: {best.cloud}/{best.cloud_region}" + (
            f"  IT CO2 mean (ranking)={ranking_carbon}  "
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
    max_delay_hours: float,
) -> None:
    if max_delay_hours <= 0:
        return
    if max_delay_hours + job.duration_hours > MAX_FORECAST_HOURS:
        typer.echo(
            f"Schedule: start times cannot be compared; delay plus duration exceeds "
            f"the {MAX_FORECAST_HOURS}h forecast."
        )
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
    max_cost_premium: float | None = None
    registry_path: Path | None = None
    gpu_util: float | None = None
    use_spot: bool | None = None
    max_delay: str = "0h"
    db_path: Path | None = None
    checkpoint: bool = False
    checkpoint_bucket: str | None = None
    checkpoint_interval: int | None = None
    resume: str | None = None
    live_pricing: bool = False
    static_pricing: bool = False
    finish_by: datetime | None = None
    carbon_budget_kg: float | None = None
    validate_sky: bool = False
    sky_smoke: bool = False
    poll_seconds: float = 60.0
    idle_tick_hours: float = 1.0
    clock: Clock | None = None
    sleep: Sleep | None = None
    probe_before_plan: bool = False

    @property
    def executing(self) -> bool:
        return not (self.dry_run or self.no_exec or self.validate_sky or self.sky_smoke)


@dataclass
class _LaunchContext:
    """Mutable state threaded through the ``run_launch`` phases.

    ``options`` stays frozen; values resolved during the launch (spot mode,
    managed mode, chosen region) are written here instead.
    """

    yaml_path: Path
    task: dict
    options: LaunchOptions
    db_path: Path
    job: JobSpec
    config: Config
    watt_time: WattTimeClient | NoForecasts
    registry: Registry
    ranking: AwsRegionRankingService
    explicit_region: str | None
    effective_finish_by: datetime | None
    effective_carbon_budget: float | None
    max_delay_hours: float
    run_id: str
    estimates: list[EstimateResult] = field(default_factory=list)
    dynamic_plan: DynamicPlanResult | None = None
    cloud: str = "aws"
    region: str = ""
    best: EstimateResult | None = None
    use_spot: bool = True
    managed: bool = False
    spot_history: dict[str, list[SpotObservation]] = field(default_factory=dict)
    advisor_bands: dict[str, int] | None = None
    plan_constraints: PlanConstraints | None = None
    region_inputs: list[RegionPlanInput] | None = None
    spot_instance_type: str = ""
    prices: PriceTable | None = None
    ordinary_spot_regions: list[str] = field(default_factory=list)
    normal_input: RegionPlanInput | None = None
    explicit_premium: bool = False
    spot_within_cost: bool = True
    checkpoint: Checkpoint | None = None

    def _patched_yaml_for_launch(self, region: str, spot: bool) -> str:
        """SkyPilot YAML for one dynamic-loop launch in ``region``."""
        return build_patched_yaml_text(
            self.task,
            self.cloud,
            region,
            use_spot=spot,
            checkpoint=self.checkpoint,
            force_on_demand=not spot,
        )


def _explicit_aws_region(task: dict) -> str | None:
    resources = task.get("resources") or {}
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


def _resume_folder(options: LaunchOptions, bucket: str) -> str:
    """The folder ``--resume`` continues in; ``ValueError`` if the run cannot be resumed."""
    db_path = _resolve_db_path(options.db_path)
    runs = []
    if db_path.exists():
        with RunLedger(db_path) as ledger:
            runs = ledger.all()
    run = next((row for row in runs if row.run_id == options.resume), None)
    if run is None:
        typer.echo(
            f"Warning: No local record of run {options.resume}. "
            "If its folder does not exist, the job starts from the beginning.",
            err=True,
        )
        return options.resume
    if run.checkpoint_uri is None:
        raise ValueError(f"Run {run.run_id} has no recorded checkpoint, so there is nothing to resume.")
    recorded_bucket, _, folder = run.checkpoint_uri.removeprefix("s3://").rstrip("/").split("/")
    if recorded_bucket != bucket:
        raise ValueError(f"Run {run.run_id} saved its checkpoints in bucket {recorded_bucket}, not {bucket}.")
    # A later resume of the same folder may be the job that is still running.
    latest = [row for row in runs if row.checkpoint_uri == run.checkpoint_uri][-1]
    for row in {run.run_id: run, latest.run_id: latest}.values():
        if row.status not in {"completed", "failed"}:
            typer.echo(
                f"Warning: run {row.run_id} may still be active (status {row.status}). "
                "Two jobs in one folder overwrite each other's checkpoints.",
                err=True,
            )
    return folder


def _checkpoint_for_run(task: dict, options: LaunchOptions, config: Config, run_id: str) -> Checkpoint:
    """Checkpoint settings for this launch; exit 1 if they cannot be used."""
    run_block = task.get("run")
    if not isinstance(run_block, str) or not run_block.strip():
        typer.echo("Error: --checkpoint needs a `run` command in the task YAML.", err=True)
        raise typer.Exit(1)
    bucket = config.checkpoint_bucket if options.checkpoint_bucket is None else options.checkpoint_bucket
    if not bucket:
        typer.echo("Error: --checkpoint needs your own S3 bucket. Pass --checkpoint-bucket NAME.", err=True)
        raise typer.Exit(1)
    if options.resume is not None and not re.fullmatch(r"[A-Za-z0-9-]{1,64}", options.resume):
        typer.echo("Error: --resume takes a run ID: letters, digits and hyphens, at most 64.", err=True)
        raise typer.Exit(1)
    interval = DEFAULT_SAVE_INTERVAL if options.checkpoint_interval is None else options.checkpoint_interval
    try:
        folder_id = run_id if options.resume is None else _resume_folder(options, parse_bucket(bucket))
        checkpoint = Checkpoint.for_run(bucket, folder_id, interval)
        checkpoint.apply(task)  # fail now, before any WattTime or AWS call
    except ValueError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(1) from err

    typer.echo("Your script must save to and load from CARBONSIGHT_CKPT_DIR itself.", err=True)
    typer.echo(f"Checkpoints: {checkpoint.uri}", err=True)
    return checkpoint


def _prepare_launch_context(yaml_path: Path, options: LaunchOptions) -> _LaunchContext:
    """Validate inputs and construct the provider clients used at launch."""
    if options.poll_seconds <= 0 or options.idle_tick_hours <= 0:
        typer.echo("Error: --poll-seconds and --idle-tick-hours must be positive.", err=True)
        raise typer.Exit(1)
    checkpoint_flags = (options.resume, options.checkpoint_bucket, options.checkpoint_interval)
    if not options.checkpoint and any(flag is not None for flag in checkpoint_flags):
        typer.echo("Error: --resume, --checkpoint-bucket and --checkpoint-interval need --checkpoint.", err=True)
        raise typer.Exit(1)

    task = yaml.safe_load(yaml_path.read_text()) or {}
    explicit_region = _explicit_aws_region(task)

    job = load_job_spec(
        yaml_path, gpu_util=options.gpu_util, task=task,
    )
    try:
        max_delay_hours = parse_duration_hours(options.max_delay)
    except ValueError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(1) from err
    carbonsight_block = carbonsight_block_from_task(task)
    effective_finish_by = resolve_finish_by(
        options.finish_by, yaml_path, carbonsight_block=carbonsight_block,
    )
    if not job.has_duration_estimate and (effective_finish_by is not None or max_delay_hours > 0):
        typer.echo("Error: deadline or delayed-start planning requires an explicit estimated duration.", err=True)
        raise typer.Exit(1)
    reg = load_registry(resolve_registry_file(options.registry_path))

    config = load_config(
        live_pricing=options.live_pricing, static_pricing=options.static_pricing
    )
    explicit_premium = premium_is_explicit(config, options.max_cost_premium)
    max_cost_premium, use_spot = resolve_preferences(
        config, options.max_cost_premium, options.use_spot, default_spot=True,
    )
    options = replace(options, max_cost_premium=max_cost_premium, use_spot=use_spot)
    run_id = uuid.uuid4().hex[:12]
    checkpoint = None
    if options.checkpoint:
        checkpoint = _checkpoint_for_run(task, options, config, run_id)
    elif options.use_spot:
        typer.echo(
            "Warning: no --checkpoint. If AWS reclaims the Spot machine, the job restarts from the beginning.",
            err=True,
        )
    if uses_hosted_rankings(config) and (effective_finish_by is not None or max_delay_hours > 0):
        typer.echo(
            "Error: --finish-by and --max-delay need raw forecasts, so they need your own WattTime login.",
            err=True,
        )
        raise typer.Exit(1)
    # A new run's checkpoint folder is empty; a resumed one is read at every launch.
    resumed = [checkpoint.uri] if checkpoint and options.resume else []
    job = resolve_job_data(job, task, config, extra_paths=resumed)
    if checkpoint and options.use_spot:
        typer.echo(
            "A restart in another region also pays to read the checkpoints, which is not "
            "included (their size is not known in advance).",
            err=True,
        )
    if not options.skip_preflight and not HAS_BOTO:
        typer.echo(f"Warning: AWS quota and region checks skipped. Run: {LAUNCH_INSTALL}", err=True)

    quota_checker = QuotaChecker() if not options.skip_preflight else None
    availability_checker = InstanceAvailabilityChecker(config) if not options.skip_preflight else None
    prices = load_prices(config, job, reg, use_spot=options.use_spot)
    enabled_regions_provider = EnabledRegionsProvider(config) if not options.skip_preflight else None
    ranking, watt_time = build_ranking_service(
        config,
        reg,
        quota_checker=quota_checker,
        availability_checker=availability_checker,
        enabled_regions_provider=enabled_regions_provider,
        prices=prices,
    )

    effective_carbon_budget = resolve_carbon_budget_kg(
        options.carbon_budget_kg, yaml_path, carbonsight_block=carbonsight_block,
    )

    gpu_spec = aws_instance_for_job(job)

    return _LaunchContext(
        yaml_path=yaml_path,
        task=task,
        options=options,
        explicit_premium=explicit_premium,
        db_path=_resolve_db_path(options.db_path),
        job=job,
        config=config,
        watt_time=watt_time,
        registry=reg,
        ranking=ranking,
        explicit_region=explicit_region,
        effective_finish_by=effective_finish_by,
        effective_carbon_budget=effective_carbon_budget,
        max_delay_hours=max_delay_hours,
        run_id=run_id,
        use_spot=options.use_spot,
        # The deadline loop relaunches by itself; other Spot jobs need SkyPilot managed jobs to restart.
        managed=options.managed or (options.use_spot and effective_finish_by is None),
        checkpoint=checkpoint,
        spot_instance_type=job.instance_type or (gpu_spec.instance_type if gpu_spec else ""),
        prices=prices,
    )


def _collect_launch_estimates(ctx: _LaunchContext) -> None:
    request = RankingRequest(
        max_cost_premium=ctx.options.max_cost_premium,
        explicit_premium=ctx.explicit_premium,
        region_pin=ctx.explicit_region,
        carbon_budget_kg=ctx.effective_carbon_budget,
    )
    deadline = ctx.effective_finish_by is not None
    ranking = rank_or_exit(
        ctx.ranking, ctx.job, request, use_spot=ctx.options.use_spot, suggest_no_spot=not deadline,
    )
    # With a deadline, no Spot worth taking means on-demand, not a failed run.
    if (
        deadline and ctx.options.use_spot and not ranking.regions
        and any(skipped.rule == "cost_ceiling" for skipped in ranking.excluded)
    ):
        typer.echo("No Spot region costs less than full price; running on-demand.", err=True)
        ctx.spot_within_cost = False
        ranking = rank_or_exit(ctx.ranking, ctx.job, request, use_spot=False)
    if not ranking.regions and ctx.explicit_region is not None:
        typer.echo(f"No eligible estimate for the pinned AWS region {ctx.explicit_region}.", err=True)
        raise typer.Exit(1)

    if not ranking.regions:
        typer.echo(
            "No regions available after enabled-region, quota, availability, and WattTime checks.",
            err=True,
        )
        raise typer.Exit(1)
    typer.echo(forecast_window_line(ranking.forecast_window))
    if ranking.price_source:
        typer.echo(f"Prices: {ranking.price_source}")
    ctx.estimates = ranking.regions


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
        if not all(row.carbon_available for row in ctx.estimates):
            typer.echo("Error: a deadline plan needs a forecast; remove the deadline to launch now.", err=True)
            raise typer.Exit(1)
        _echo_finish_by_source(ctx.effective_finish_by, options.finish_by)
        normal = ctx.ranking.normal_region(ctx.job, ctx.explicit_region)
        normal_code = normal[0] if normal else None
        plan_constraints, region_inputs = _build_dynamic_plan_inputs(
            ctx.registry,
            ctx.watt_time,
            ctx.job,
            ctx.estimates,
            now_utc=options.clock() if options.clock else datetime.now(UTC),
            effective_finish_by=ctx.effective_finish_by,
            effective_carbon_budget=ctx.effective_carbon_budget,
            max_cost_premium=options.max_cost_premium,
            normal_region=normal_code,
        )
        ctx.normal_input = next((r for r in region_inputs if r.cloud_region == normal_code), None)
        eligible = {e.cloud_region for e in ctx.estimates}
        # The normal region is only compared with, unless the job may run there too.
        region_inputs = [r for r in region_inputs if r.cloud_region != normal_code or normal_code in eligible]
        if normal:
            _echo_normal_region(*normal, compared=ctx.normal_input is not None, use_spot=options.use_spot and ctx.spot_within_cost)
        if ctx.checkpoint is not None and options.use_spot and ctx.spot_within_cost:
            typer.echo(
                f"Planning for each Spot reclaim to lose {UNSAVED_WORK_HOURS * 60:g} minutes of work "
                "(assumed). After one, your checkpoint folder shows when the last save landed."
            )
        plan_constraints = replace(
            plan_constraints, allow_spot=options.use_spot, spot_within_cost=ctx.spot_within_cost,
        )
        # An on-demand ranking already applied the cost limit. The planner's cost also counts
        # start-up time, so checking it again would drop regions that passed. Prices do not change
        # with the start time.
        on_demand_ranked = not (options.use_spot and ctx.spot_within_cost)
        if on_demand_ranked and all(e.expected_cost_usd is not None for e in ctx.estimates):
            plan_constraints = replace(plan_constraints, max_cost_premium=math.inf)
        ctx.plan_constraints = plan_constraints
        ctx.region_inputs = region_inputs
        candidate_regions = [r.cloud_region for r in region_inputs]
        ctx.spot_history = _load_spot_history(
            ctx.db_path, candidate_regions, ctx.spot_instance_type,
        )
        ctx.advisor_bands = _load_advisor_bands(ctx.spot_instance_type, candidate_regions)
        prober: Prober | None = None
        if (
            options.executing and not unavailable and options.use_spot and ctx.spot_within_cost
            and options.probe_before_plan
        ):
            prober = _make_prober(ctx.config, ctx.job.gpu_type, ctx.spot_instance_type)
        if prober is not None:
            _probe_before_plan(
                prober,
                candidate_regions,
                ctx.spot_history,
                store_path=ctx.db_path,
                instance_type=ctx.spot_instance_type,
                advisor_bands=ctx.advisor_bands,
                now=options.clock() if options.clock else datetime.now(UTC),
                run_id=ctx.run_id,
            )
        region, use_spot, best, ctx.dynamic_plan = _pick_region_with_dynamic_plan(
            ctx.job,
            ctx.estimates,
            plan_constraints,
            region_inputs,
            effective_finish_by=ctx.effective_finish_by,
            observations=ctx.spot_history,
            lifetime_bucket_hours=DEFAULT_BUCKET_HOURS,
            advisor_bands=ctx.advisor_bands,
            prices=ctx.prices,
            normal=ctx.normal_input,
            checkpointed=ctx.checkpoint is not None,
        )
        ctx.region = region
        ctx.use_spot = use_spot
        ctx.best = best
    else:
        if ctx.use_spot and not options.sky_smoke and len(ctx.estimates) > 1:
            ctx.ordinary_spot_regions = _ordered_spot_regions(ctx, fetch_scores=options.executing)[
                :MAX_ORDINARY_SPOT_REGIONS
            ]
        cloud, region, best = _pick_static_region(
            ctx.estimates,
            preferred_region=next(iter(ctx.ordinary_spot_regions), None),
            show_totals=unavailable is None,
        )
        ctx.cloud = cloud
        ctx.region = region
        ctx.best = best
        if not unavailable:
            _maybe_echo_carbon_schedule(
                ctx.registry, ctx.watt_time, ctx.job, region, ctx.max_delay_hours
            )


def _record_plan(ctx: _LaunchContext, ledger: RunLedger) -> None:
    best = ctx.best
    assert best is not None
    cost = carbon = None
    if ctx.job.has_duration_estimate and aws_job_estimate_unavailable(ctx.job) is None:
        if ctx.dynamic_plan is not None:
            cost = ctx.dynamic_plan.total_cost_usd
            if ctx.dynamic_plan.forecast_coverage_complete:
                carbon = ctx.dynamic_plan.total_carbon_kg
        else:
            cost = best.expected_cost_usd
            carbon = best.expected_co2_kg_mean if best.carbon_available else None
    if not ledger.plan(ctx.run_id, region=ctx.region, use_spot=ctx.use_spot, cost_usd=cost, co2_kg=carbon):
        raise RuntimeError(f"Run {ctx.run_id} is no longer awaiting its plan")


def _ordered_spot_regions(
    ctx: _LaunchContext, eligible_regions: set[str] | None = None, *, fetch_scores: bool = True
) -> list[str]:
    visible = [
        row for row in ctx.estimates
        if eligible_regions is None or row.cloud_region in eligible_regions
    ]
    if fetch_scores and len(visible) > 1 and ctx.job.instance_type:
        scores = get_spot_placement_scores(
            ctx.job.instance_type, ctx.job.num_nodes, [row.cloud_region for row in visible]
        )
        visible.sort(key=lambda row: (row.expected_co2_kg_mean, -scores.get(row.cloud_region, 0)))
    return [row.cloud_region for row in visible]


def _execute_deadline_launch(ctx: _LaunchContext) -> ExecutionResult:
    """Deadline path: monitored event loop (launch, poll, relaunch after preemption)."""
    options = ctx.options
    assert ctx.plan_constraints is not None and ctx.region_inputs is not None
    runner = SkyRunner(
        ctx._patched_yaml_for_launch,
        cwd=ctx.yaml_path.parent.resolve(),
        run_id=ctx.run_id,
        yes=options.yes,
    )
    last_save = None
    if ctx.checkpoint is not None:
        bucket, _, folder = ctx.checkpoint.uri.removeprefix("s3://").partition("/")
        def last_save() -> LastSave | None:
            return S3DataReader(ctx.config).last_save(bucket, folder)

    with _spot_recorder(ctx.db_path, ctx.spot_instance_type, ctx.advisor_bands, ctx.run_id) as record:
        spot_regions = (
            _ordered_spot_regions(ctx, {region.cloud_region for region in ctx.region_inputs})
            if options.use_spot else None
        )
        return _execute_dynamic_run(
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
            on_observation=record,
            spot_regions=spot_regions,
            advisor_bands=ctx.advisor_bands,
            prices=ctx.prices,
            normal=ctx.normal_input,
            checkpointed=ctx.checkpoint is not None,
            last_save=last_save,
        )


def _dispatch_launch(ctx: _LaunchContext) -> ExecutionResult | None:
    """Patch the YAML and run the selected launch mode (or a non-launch exit)."""
    options = ctx.options
    patched = build_patched_yaml_text(
        ctx.task, ctx.cloud, ctx.region, use_spot=ctx.use_spot, checkpoint=ctx.checkpoint,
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
    sky_cwd = ctx.yaml_path.parent.resolve()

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
            patched, managed=False, yes=True, dryrun=True, cwd=sky_cwd,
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
        smoke_yaml = yaml.dump(smoke_data, default_flow_style=False, sort_keys=False)
        typer.echo("\nSky smoke test: minimal job with `sky launch --down` (auto teardown)...")
        exit_code = launch_skypilot_with_patched_yaml(
            smoke_yaml, managed=False, yes=True, down=True, cwd=sky_cwd,
        )
        raise typer.Exit(exit_code)

    if ctx.checkpoint is not None:
        typer.echo(f"Continue later with --resume {ctx.checkpoint.directory.rsplit('/', 1)[1]}", err=True)
    if ctx.effective_finish_by is not None:
        return _execute_deadline_launch(ctx)
    return _execute_foreground_launch(ctx, patched, sky_cwd)


def _echo_cleanup(handle: SkyHandle | None) -> None:
    if handle is not None:
        name = handle.cluster_name
        typer.echo(f"Inspect or tear down cluster {name} with: sky down {name}", err=True)


def _estimate_execution(
    outcome: ExecutionResult,
    job: JobSpec,
    watt_time: WattTimeClient,
    mappings: Mapping[str, list[tuple[str, float]]],
    *,
    basis: str,
    prices: PriceTable | None = None,
) -> None:
    if not outcome.segments:
        return
    hours = observed_duration_hours(outcome.segments)
    outcome.duration_basis = basis if hours is not None else None
    outcome.totals = ObservedTotals(duration_hours=hours)
    if hours is None:
        outcome.detail = "SkyPilot task timestamps unavailable or incomplete"
    elif reason := aws_job_estimate_unavailable(job):
        outcome.detail = reason
    elif any(not region for region, _, _, _ in outcome.segments):
        outcome.detail = "SkyPilot launch region is unknown"
    else:
        try:
            outcome.totals = JobCarbonEstimator(watt_time, prices=prices).observed_totals(job, mappings, outcome.segments)
            missing = [
                metric for metric, value in (
                    ("carbon", outcome.totals.co2_kg), ("cost", outcome.totals.cost_usd),
                ) if value is None
            ]
            if missing:
                outcome.detail = f"unavailable post-run {' and '.join(missing)} evidence"
        except KeyboardInterrupt:
            outcome.exit_code = 130
            outcome.detail = "post-run estimation interrupted"
        except Exception:
            outcome.detail = "post-run estimates unavailable"
    _echo_actual_totals(outcome.totals, basis=basis)
    if outcome.detail:
        typer.echo(f"  {outcome.detail}", err=True)


def _execute_foreground_launch(ctx: _LaunchContext, patched: str, sky_cwd: Path) -> ExecutionResult:
    mode = JobMode.SPOT if ctx.use_spot else JobMode.ON_DEMAND
    handle = SkyHandle(f"cs-{ctx.run_id}", ctx.region, mode)
    if ctx.managed:
        task = yaml.safe_load(patched)
        task["name"] = handle.cluster_name
        patched = yaml.safe_dump(task, sort_keys=False)
    outcome = ExecutionResult(handle=None if ctx.managed else handle)
    clock = ctx.options.clock or (lambda: datetime.now(UTC))
    submitted_at = clock()
    try:
        outcome.exit_code = launch_skypilot_with_patched_yaml(
            patched, managed=ctx.managed, yes=ctx.options.yes, cwd=sky_cwd,
            cluster_name=None if ctx.managed else handle.cluster_name,
        )
    except KeyboardInterrupt:
        outcome.interrupted = True
        outcome.exit_code = 130
        outcome.status = "interrupted"

    except OSError as exc:
        outcome.detail = f"SkyPilot launch outcome unavailable: {exc}"
        typer.echo(outcome.detail, err=True)

    runner = SkyRunner(ctx._patched_yaml_for_launch, cwd=sky_cwd, run_id=ctx.run_id)
    observation = None
    try:
        observation = runner.job(handle, managed=True) if ctx.managed else runner.job(handle)
        if observation is not None:
            observation = _validate_task_interval(
                observation, submitted_at, clock(), require_start=not ctx.managed,
            )
    except KeyboardInterrupt:
        outcome.interrupted = True
        outcome.exit_code = 130
        outcome.status = "interrupted"

    if observation is not None:
        outcome.segments.append((handle.region, mode.value, observation.start, observation.end))
        outcome.status = {
            SkyStatus.SUCCEEDED: "completed",
            SkyStatus.FAILED: "failed",
            SkyStatus.CANCELLED: "interrupted",
            SkyStatus.PREEMPTED: "failed",
        }.get(observation.status, outcome.status)
        if outcome.status in {"failed", "interrupted"} and outcome.exit_code == 0:
            outcome.exit_code = 1
        _estimate_execution(
            outcome, ctx.job, ctx.watt_time,
            {row.cloud_region: row.watttime_regions for row in ctx.estimates},
            basis=OBSERVED_TASK_WINDOW, prices=ctx.prices,
        )
    if outcome.status == "unknown" and not outcome.detail:
        outcome.detail = "SkyPilot terminal job status unavailable"
        typer.echo(outcome.detail, err=True)
    if outcome.interrupted or outcome.status == "unknown":
        if ctx.managed:
            typer.echo(f"Inspect managed job {handle.job_id or handle.cluster_name} with sky jobs queue.", err=True)
        else:
            _echo_cleanup(handle)
    return outcome


def _require_sky_observations() -> None:
    try:
        help_result = subprocess.run(
            ["sky", "queue", "--help"], capture_output=True, text=True, timeout=15,
        )
        supported = help_result.returncode == 0 and bool(
            re.search(r"--output[^\n]*\bjson\b", help_result.stdout, re.IGNORECASE)
        )
    except (OSError, subprocess.TimeoutExpired):
        supported = False
    if not supported:
        typer.echo(
            "SkyPilot needs `sky queue --output json` for observed execution. "
            "Upgrade SkyPilot (for example to 0.14.2 or later).",
            err=True,
        )
        raise typer.Exit(1)


def _require_launch_capabilities(ctx: _LaunchContext) -> None:
    options = ctx.options
    if not options.executing:
        return
    _require_sky_cli()
    if ctx.effective_finish_by is not None or not ctx.managed:
        _require_sky_observations()


def _plan_and_dispatch(ctx: _LaunchContext, ledger: RunLedger | None = None) -> ExecutionResult | None:
    _collect_launch_estimates(ctx)
    _require_launch_capabilities(ctx)
    _select_region(ctx)
    if ledger is not None:
        _record_plan(ctx, ledger)
    return _dispatch_launch(ctx)


def run_launch(yaml_path: Path, options: LaunchOptions) -> None:
    """Shared launch entry point for `run` and `train --launch`."""
    ctx = _prepare_launch_context(yaml_path, options)
    if not options.executing:
        _plan_and_dispatch(ctx)
        return

    decision_utc = options.clock() if options.clock else datetime.now(UTC)
    baseline = ctx.ranking.immediate_on_demand_baseline(ctx.job, decision_utc, region_pin=ctx.explicit_region)
    with RunLedger(ctx.db_path) as ledger:
        uri = ctx.checkpoint.uri if ctx.checkpoint else None
        ledger.start(ctx.run_id, ctx.job, baseline, checkpoint_uri=uri)
        try:
            outcome = _plan_and_dispatch(ctx, ledger)
        except KeyboardInterrupt:
            ledger.finish(ctx.run_id, status="interrupted", detail="launch planning or setup interrupted")
            raise
        except Exception:
            ledger.finish(ctx.run_id, status="failed", detail="launch planning or setup failed")
            raise

        assert outcome is not None
        detail = " ".join(part for part in (outcome.failed, outcome.detail) if part)
        if outcome.status == "deadline_expired":
            detail = f"Finish-by deadline reached. {detail}".strip()
        ledger.finish(
            ctx.run_id, status=outcome.status, detail=detail, segments=outcome.segments,
            totals=outcome.totals, duration_basis=outcome.duration_basis,
        )
    if outcome.interrupted:
        raise typer.Exit(130)
    if outcome.exit_code != 0:
        raise typer.Exit(outcome.exit_code)


def run_cmd(
    yaml_path: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Path to SkyPilot-style job YAML",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print patched YAML only, do not launch"),
    no_exec: bool = typer.Option(False, "--no-exec", help="Pick region and patch YAML but skip launch"),
    skip_preflight: bool = typer.Option(
        False,
        "--skip-preflight",
        help="Skip AWS preflight (enabled regions, GPU quota, instance offerings)",
    ),
    managed: bool = typer.Option(False, "--managed", help="Use sky jobs launch (managed spot) instead of sky launch"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Pass --yes to SkyPilot (skip confirmation prompt)"),
    max_cost_premium: float | None = typer.Option(
        None, "--max-cost-premium", min=0.0,
        help="Max extra cost vs cheapest region (0.20 = up to 20%% more). Greener region wins within budget.",
    ),
    registry_path: Path | None = typer.Option(None, "--registry", help="Override path to registry JSON"),
    gpu_util: float | None = typer.Option(
        None,
        "--gpu-util", min=0.0, max=1.0,
        help="Observed GPU utilization in [0, 1] for the power model.",
    ),
    spot: bool | None = typer.Option(
        None,
        "--spot/--no-spot",
        help="Use spot instances for cost estimates and YAML patch (default: on).",
    ),
    max_delay: str = typer.Option(
        "0h",
        "--max-delay",
        help="Longest start delay for greener carbon (d, h, m, s; e.g. 6h). 0h = run immediately.",
    ),
    db_path: Path | None = typer.Option(
        None, "--db", help="SQLite DB path for run tracking (default: ~/.carbonsight/runs.db).",
    ),
    checkpoint: bool = typer.Option(
        False,
        "--checkpoint/--no-checkpoint",
        help="Mount checkpoint storage and pass stop signals to your script (default: off).",
    ),
    checkpoint_bucket: str | None = typer.Option(
        None,
        "--checkpoint-bucket",
        help="Your own S3 bucket for checkpoints (default: CARBONSIGHT_CHECKPOINT_BUCKET).",
    ),
    checkpoint_interval: int | None = typer.Option(
        None,
        "--checkpoint-interval",
        help="Sets CARBONSIGHT_SAVE_STEPS for your script (default: 500).",
    ),
    resume: str | None = typer.Option(
        None,
        "--resume",
        help="With --checkpoint: continue from the checkpoints of an earlier run ID.",
    ),
    live_pricing: bool = typer.Option(
        False,
        "--live-pricing",
        help="Use your account's live AWS prices (the default when credentials exist).",
    ),
    static_pricing: bool = typer.Option(
        False,
        "--static-pricing",
        help="Use the packaged AWS public price list instead of live prices.",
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
            use_spot=spot,
            max_delay=max_delay,
            db_path=db_path,
            checkpoint=checkpoint,
            checkpoint_bucket=checkpoint_bucket,
            checkpoint_interval=checkpoint_interval,
            resume=resume,
            live_pricing=live_pricing,
            static_pricing=static_pricing,
            finish_by=parsed_finish_by,
            carbon_budget_kg=carbon_budget,
            validate_sky=validate_sky,
            sky_smoke=sky_smoke,
            poll_seconds=poll_seconds,
            idle_tick_hours=idle_tick_hours,
            probe_before_plan=probe_before_plan,
        ),
    )
