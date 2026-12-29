"""Dynamic event loop in ``run.py``: fake clock + fake SkyPilot runner (no real sky calls)."""

import json
import sqlite3
import subprocess
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import typer
from carbonsight_cli.commands import run as run_mod
from carbonsight_cli.commands.run import (
    SkyHandle,
    SkyJobObservation,
    SkyLaunchUncertainError,
    SkyRunner,
    SkyStatus,
    _run_dynamic_loop,
)
from carbonsight_core.cloud.aws.probe import ProbeResult
from carbonsight_core.cloud.aws.s3_data import LastSave, S3DataReader
from carbonsight_core.data_transfer import DataMove
from carbonsight_core.models import JobSpec
from carbonsight_core.planning import (
    DynamicEventType,
    DynamicJob,
    JobMode,
    PlanConstraints,
    RegionPlanInput,
    SchedulerCandidate,
    SchedulerDecision,
)

T0 = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
REGION = "us-west-2"


class FakeClock:
    """``sleep`` advances the clock, so the loop runs instantly."""

    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class FakeRunner:
    """Scripted SkyRunner: ``launches`` gives launch results, ``polls`` per-launch status lists."""

    def __init__(self, launches: list[bool], polls: list[list[SkyStatus | SkyJobObservation]]) -> None:
        self._launch_ok = list(launches)
        self._polls = [list(p) for p in polls]
        self.launched: list[SkyHandle] = []
        self.launch_requests: list[tuple[str, JobMode]] = []
        self.torn_down: list[SkyHandle] = []
        self._current = -1
        self.launch_times: dict[str, datetime] = {}
        self.clock = None

    def launch(self, region: str, mode: JobMode) -> SkyHandle | None:
        self.launch_requests.append((region, mode))
        ok = self._launch_ok.pop(0) if self._launch_ok else True
        if not ok:
            return None
        self._current += 1
        handle = SkyHandle(cluster_name=f"cs-test-{self._current}", region=region, mode=mode)
        self.launched.append(handle)
        self.launch_times[handle.cluster_name] = self.clock() if self.clock else T0
        return handle

    def poll(self, handle: SkyHandle) -> SkyJobObservation:
        script = self._polls[self.launched.index(handle)]
        observation = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(observation, SkyJobObservation):
            return observation
        start = self.launch_times[handle.cluster_name]
        if observation is SkyStatus.UNKNOWN:
            return SkyJobObservation(observation, None, None)
        end = start + timedelta(minutes=15) if self.clock is None else self.clock()
        return SkyJobObservation(observation, start, end if observation is not SkyStatus.RUNNING else None)

    def teardown(self, handle: SkyHandle) -> None:
        self.torn_down.append(handle)


class ScriptedJob(DynamicJob):
    """DynamicJob whose ``decide`` returns scripted spot launches (deterministic for tests)."""

    def decide(self, state):  # type: ignore[override]
        return _spot_decision()


def _spot_decision() -> SchedulerDecision:
    chosen = SchedulerCandidate(
        region=REGION,
        mode=JobMode.SPOT,
        cost_rate_usd_per_hr=1.0,
        carbon_rate_kg_per_hr=0.1,
        expected_lifetime_hours=4.0,
    )
    return SchedulerDecision(chosen=chosen, safety_net=False, reason="test")


def _regions() -> list[RegionPlanInput]:
    return [
        RegionPlanInput(
            cloud_region=REGION,
            watttime_regions=[("PACW", 1.0)],
            forecast_period_seconds=3600,
            forecast_points=[
                {"point_time": (T0 + timedelta(hours=i)).isoformat(), "value": 200.0}
                for i in range(48)
            ],
        ),
    ]


def _constraints(deadline_hours: float, cold_start_hours: float = 0.0) -> PlanConstraints:
    return PlanConstraints(
        deadline_utc=T0 + timedelta(hours=deadline_hours),
        now_utc=T0,
        cold_start_hours=cold_start_hours,
    )


def _loop(dyn: DynamicJob, runner: FakeRunner, clock: FakeClock, **kwargs):
    if isinstance(runner, FakeRunner):
        runner.clock = clock
    return _run_dynamic_loop(
        dyn,
        dyn.make_initial_state(),
        runner,  # type: ignore[arg-type]
        clock=clock,
        sleep=clock.sleep,
        poll_seconds=kwargs.pop("poll_seconds", 900.0),
        idle_tick_hours=kwargs.pop("idle_tick_hours", 1.0),
        **kwargs,
    )


def _types(dyn: DynamicJob) -> list[DynamicEventType]:
    return [e.event_type for e in dyn.events]


class TestDynamicLoop:
    def test_launch_then_succeed(self) -> None:
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        dyn = ScriptedJob(job, _constraints(10.0), _regions(), [], simulate_preemption=False)
        runner = FakeRunner([True], [[SkyStatus.RUNNING, SkyStatus.RUNNING, SkyStatus.SUCCEEDED]])
        out = _loop(dyn, runner, FakeClock(T0))

        assert out.failed is None and not out.interrupted
        assert out.state.progress_hours >= job.duration_hours
        assert _types(dyn) == [DynamicEventType.LAUNCH, DynamicEventType.COMPLETE]
        assert runner.torn_down == runner.launched
        assert out.handle is None
        assert len(out.segments) == 1
        assert dyn.finalize(out.state).deadline_met

    def test_preempt_then_relaunch(self) -> None:
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=2.0)
        dyn = ScriptedJob(job, _constraints(20.0), _regions(), [], simulate_preemption=False)
        runner = FakeRunner(
            [True, True],
            [[SkyStatus.RUNNING, SkyStatus.PREEMPTED], [SkyStatus.SUCCEEDED]],
        )
        out = _loop(dyn, runner, FakeClock(T0))

        assert _types(dyn) == [
            DynamicEventType.LAUNCH,
            DynamicEventType.PREEMPT,
            DynamicEventType.LAUNCH,
            DynamicEventType.COMPLETE,
        ]
        assert len(runner.launched) == 2
        assert runner.torn_down == runner.launched
        assert len(out.segments) == 2
        assert out.failed is None
        assert dyn.finalize(out.state).deadline_met

    def test_safety_net_launches_ondemand_without_simulating_completion(self) -> None:
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=2.0)
        # slack (2.5h - 2h) < 2 * cold_start (1h): the Safety Net fires immediately
        dyn = DynamicJob(
            job, _constraints(2.5, cold_start_hours=0.5), _regions(), [], simulate_preemption=False,
        )
        runner = FakeRunner([True], [[SkyStatus.RUNNING, SkyStatus.SUCCEEDED]])
        out = _loop(dyn, runner, FakeClock(T0), poll_seconds=60.0)

        assert runner.launch_requests == [(REGION, JobMode.ON_DEMAND)]
        assert _types(dyn)[0] == DynamicEventType.SAFETY_NET
        assert _types(dyn)[-1] == DynamicEventType.COMPLETE
        assert len(out.segments) == 1

    def test_launch_failure_retries_then_launches(self) -> None:
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        dyn = ScriptedJob(job, _constraints(10.0), _regions(), [], simulate_preemption=False)
        runner = FakeRunner([False, True], [[SkyStatus.SUCCEEDED]])
        out = _loop(dyn, runner, FakeClock(T0))

        assert _types(dyn) == [
            DynamicEventType.IDLE,
            DynamicEventType.LAUNCH,
            DynamicEventType.COMPLETE,
        ]
        assert "launch failed" in dyn.events[0].notes
        assert out.failed is None
        sources = [(obs.source, obs.available) for obs in dyn.trackers[REGION].observations]
        assert sources == [("launch", False), ("launch", True)]

    def test_spot_failover_uses_ranked_eligible_regions_and_tracks_actual_region(
        self,
    ) -> None:
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        region = _regions()[0]
        alternate = "us-east-1"
        dyn = DynamicJob(
            job, _constraints(10.0), [region, replace(region, cloud_region=alternate)], [],
            simulate_preemption=False,
        )
        runner = FakeRunner([False, True], [[SkyStatus.SUCCEEDED]])
        out = _loop(
            dyn, runner, FakeClock(T0),
            spot_regions=[alternate, REGION],
            poll_seconds=1,
        )

        assert runner.launch_requests[0] == (alternate, JobMode.SPOT)
        assert runner.launch_requests == [(alternate, JobMode.SPOT), (REGION, JobMode.SPOT)]
        assert out.failed is None
        assert [segment[0] for segment in out.segments] == [REGION]
        assert dyn.initial_launch is not None and dyn.initial_launch.region == REGION

    @pytest.mark.parametrize("refusals", [3, 10_000])
    def test_spot_is_retried_until_it_appears_or_time_runs_short(self, refusals) -> None:
        class Runner(FakeRunner):
            def launch(self, region, mode):
                if mode is JobMode.SPOT and len(self.launch_requests) < refusals:
                    self.launch_requests.append((region, mode))
                    return None
                return super().launch(region, mode)

        dyn = DynamicJob(
            JobSpec(gpu_type="H100", gpu_count=1, duration_hours=4.0), _constraints(12.0), _regions(), [],
            simulate_preemption=False, checkpointed=True,
        )
        clock = FakeClock(T0)
        runner = Runner([], [[SkyStatus.SUCCEEDED]])
        runner.clock = clock
        out = _loop(dyn, runner, clock, spot_regions=[REGION])

        assert out.status == "completed" and len(out.segments) == 1
        appeared = refusals == 3
        assert runner.launched[0].mode is (JobMode.SPOT if appeared else JobMode.ON_DEMAND)
        assert [h.mode for h in runner.launched] == [runner.launched[0].mode]
        # Spot never appearing still leaves the whole job time to run.
        assert runner.launch_times[runner.launched[0].cluster_name] + timedelta(hours=4) <= T0 + timedelta(hours=12)

    def test_many_refusals_do_not_end_the_run(self) -> None:
        dyn = DynamicJob(
            JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0), _constraints(10.0), _regions(), [],
            simulate_preemption=False,
        )
        runner = FakeRunner([False] * 8 + [True], [[SkyStatus.SUCCEEDED]])
        out = _loop(dyn, runner, FakeClock(T0), spot_regions=[REGION])

        assert len(runner.launch_requests) == 9
        assert out.failed is None and out.status == "completed"

    def test_ambiguous_launch_stops_without_marking_capacity_failure(self) -> None:
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        dyn = ScriptedJob(job, _constraints(10.0), _regions(), [], simulate_preemption=False)
        runner = SkyRunner(
            lambda region, spot: "", cwd=None, run_id="abc",
            launch_fn=lambda *a, **k: 1,
        )
        out = _loop(dyn, runner, FakeClock(T0))

        assert out.failed and "cs-abc-1" in out.failed
        assert out.status == "unknown" and run_mod.observed_duration_hours(out.segments) is None
        assert dyn.trackers[REGION].observations == []
        assert out.segments == [(REGION, "spot", None, None)]

    @pytest.mark.parametrize("duration_hours", [0.25, 10.0])
    def test_deadline_with_job_still_running(self, duration_hours) -> None:
        job = JobSpec(gpu_type="H100", duration_hours=duration_hours)
        dyn = ScriptedJob(job, _constraints(1.0), _regions(), [], simulate_preemption=False)
        runner = FakeRunner([True], [[SkyStatus.RUNNING]])
        out = _loop(dyn, runner, FakeClock(T0))

        assert out.state.progress_hours == 1.0
        assert not dyn.completed
        assert DynamicEventType.COMPLETE not in _types(dyn)
        assert out.handle is not None  # left up; run_launch tells the user to `sky down`
        assert out.segments == [(REGION, "spot", T0, None)]
        result = dyn.finalize(out.state)
        assert not result.deadline_met
        assert result.events[-1].event_type == DynamicEventType.MISSED_DEADLINE

    def test_unreadable_status_gives_up(self) -> None:
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        dyn = ScriptedJob(job, _constraints(10.0), _regions(), [], simulate_preemption=False)
        runner = FakeRunner([True], [[SkyStatus.UNKNOWN]])
        out = _loop(dyn, runner, FakeClock(T0), max_unknown_polls=3)

        assert out.failed is not None and "job status" in out.failed
        assert out.status == "unknown" and run_mod.observed_duration_hours(out.segments) is None

    def test_failed_job_stops_loop(self) -> None:
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        dyn = ScriptedJob(job, _constraints(10.0), _regions(), [], simulate_preemption=False)
        runner = FakeRunner([True], [[SkyStatus.FAILED]])
        out = _loop(dyn, runner, FakeClock(T0))

        assert out.failed is not None and "job failed" in out.failed
        assert out.status == "failed" and run_mod.observed_duration_hours(out.segments) is not None

    def test_wait_when_nothing_to_launch(self) -> None:
        class WaitingJob(DynamicJob):
            def decide(self, state):  # type: ignore[override]
                return SchedulerDecision(chosen=None, safety_net=False, reason="wait")

        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        dyn = WaitingJob(job, _constraints(3.0), _regions(), [], simulate_preemption=False)
        runner = FakeRunner([], [])
        out = _loop(dyn, runner, FakeClock(T0), idle_tick_hours=1.0)

        assert runner.launch_requests == []
        assert set(_types(dyn)) == {DynamicEventType.IDLE}
        assert len(dyn.events) == 3  # one per hour until the deadline
        assert out.state.progress_hours == 0.0


class TestLifetimePriorWiring:
    def test_prior_line_assumed_without_history(self, capsys) -> None:
        run_mod._echo_lifetime_prior({}, 0.25)
        assert "assumed default 4h (no observations)" in capsys.readouterr().out

    def test_load_history_and_prior_line_from_store(self, tmp_path, capsys) -> None:
        from carbonsight_core.spot_history import SpotObservationStore, StoredObservation

        db = tmp_path / "runs.db"
        with SpotObservationStore(db) as store:
            store.add_many(
                [
                    StoredObservation(T0, REGION, "p4d.24xlarge", True, "launch", "r1"),
                    StoredObservation(
                        T0 + timedelta(hours=3), REGION, "p4d.24xlarge", False, "preemption", "r1"
                    ),
                ]
            )
        history = run_mod._load_spot_history(db, [REGION, "eu-west-1"], "p4d.24xlarge")
        assert len(history[REGION]) == 2 and history["eu-west-1"] == []
        run_mod._echo_lifetime_prior(history, 0.25)
        out = capsys.readouterr().out
        assert "from 2 observations" in out and "1 lifetime samples" in out
        assert run_mod._load_spot_history(db, [REGION], "") == {}

    def test_advisor_bands_printed_with_honest_label(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            run_mod, "fetch_advisor_bands", lambda itype, regions: {REGION: 4}
        )
        bands = run_mod._load_advisor_bands("p4d.24xlarge", [REGION])
        assert bands == {REGION: 4}
        out = capsys.readouterr().out
        assert ">20%" in out and "relative regional weights" in out

    def test_advisor_failure_fails_open(self, monkeypatch, capsys) -> None:
        def boom(itype, regions):
            raise run_mod.SpotAdvisorError("down")

        monkeypatch.setattr(run_mod, "fetch_advisor_bands", boom)
        assert run_mod._load_advisor_bands("p4d.24xlarge", [REGION]) is None
        assert "spot advisor unavailable" in capsys.readouterr().err

    def test_advisor_skipped_without_instance_type(self) -> None:
        assert run_mod._load_advisor_bands("", [REGION]) is None

    def test_prior_line_mentions_advisor(self, capsys) -> None:
        run_mod._echo_lifetime_prior({}, 0.25, {REGION: 1})
        assert "scaled by advisor band" in capsys.readouterr().out

    def test_probe_before_plan_feeds_history_and_store(self, tmp_path) -> None:
        from carbonsight_core.spot_history import SpotObservationStore

        db = tmp_path / "runs.db"
        calls: list[str] = []
        results = {REGION: True, "eu-west-1": False, "ap-south-1": None}

        def prober(region: str) -> ProbeResult:
            calls.append(region)
            return ProbeResult(region, "p4d.24xlarge", results[region], "fake")

        history: dict = {REGION: [], "eu-west-1": [], "ap-south-1": []}
        run_mod._probe_before_plan(
            prober,
            [REGION, "eu-west-1", "ap-south-1"],
            history,
            store_path=db,
            instance_type="p4d.24xlarge",
            advisor_bands={REGION: 4},
            now=T0,
        )
        assert calls == [REGION, "eu-west-1", "ap-south-1"]  # exactly one probe per region
        assert [(o.available, o.source) for o in history[REGION]] == [(True, "probe")]
        assert [o.available for o in history["eu-west-1"]] == [False]
        assert history["ap-south-1"] == []  # inconclusive is not recorded
        with SpotObservationStore(db) as store:
            rows = store.observations(REGION, "p4d.24xlarge")
            assert [(r.source, r.advisor_band) for r in rows] == [("probe", 4)]
            assert len(store.observations("eu-west-1", "p4d.24xlarge")) == 1
            assert store.observations("ap-south-1", "p4d.24xlarge") == []

    def test_make_prober_needs_instance_type(self, capsys) -> None:
        assert run_mod._make_prober(object(), "UNKNOWN", "") is None
        assert "probing disabled" in capsys.readouterr().err


@pytest.mark.parametrize("failure", ["open", "write"])
def test_spot_history_failure_warns_and_allows_execution(tmp_path, monkeypatch, capsys, failure):
    path = tmp_path / "history.db"
    error = sqlite3.OperationalError("disk unavailable")
    if failure == "open":
        monkeypatch.setattr(run_mod, "SpotObservationStore", Mock(side_effect=error))
    else:
        store = run_mod.SpotObservationStore(path)
        monkeypatch.setattr(run_mod, "SpotObservationStore", lambda path: store)
        monkeypatch.setattr(store, "add", Mock(side_effect=error))
        monkeypatch.setattr(store, "close", Mock(wraps=store.close))

    with run_mod._spot_recorder(path, "g4dn.xlarge", None, "run") as record:
        record(REGION, run_mod.SpotObservation(T0, True, "launch"))
    assert "not persisted (disk unavailable)" in capsys.readouterr().err
    if failure == "write":
        store.close.assert_called_once_with()


def _cp(returncode: int, stdout: str = "") -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")


class TestSkyRunner:
    HANDLE = SkyHandle(cluster_name="cs-abc-1", region=REGION, mode=JobMode.SPOT)

    def _runner(self, run_fn, launch_fn=None) -> SkyRunner:
        return SkyRunner(
            lambda region, spot: f"yaml {region} {spot}",
            cwd=None,
            run_id="abc",
            run_fn=run_fn,
            launch_fn=launch_fn or (lambda *a, **k: 0),
        )

    def test_poll_reads_only_the_bound_job_id_from_prefixed_queue(self) -> None:
        handle = replace(self.HANDLE)
        job = {
            "job_id": 7, "job_name": "training", "username": "tester", "user_hash": "1234abcd",
            "submitted_at": T0.timestamp() - 60, "start_at": T0.timestamp(), "end_at": None,
            "status": "RUNNING", "resources": "1x {T4:1}", "log_path": "sky_logs/job",
            "metadata": {}, "links": {},
        }
        unrelated = {**job, "job_id": 8, "status": "SUCCEEDED"}
        replies = iter([[job], [unrelated, {**job, "status": "FAILED"}], [unrelated]])

        def run_fn(cmd, **kwargs):
            assert cmd == ["sky", "queue", "--output", "json", handle.cluster_name]
            output = json.dumps({handle.cluster_name: next(replies), "other-cluster": [unrelated]}, indent=2)
            return _cp(0, f"INFO: Fetching job queue for: {handle.cluster_name}\n{output}\n")

        runner = self._runner(run_fn)
        assert runner.job(handle) == SkyJobObservation(SkyStatus.RUNNING, T0, None, T0 - timedelta(seconds=60))
        assert handle.job_id == 7
        assert runner.poll(handle).status is SkyStatus.FAILED
        assert runner.poll(handle).status is SkyStatus.UNKNOWN

    @pytest.mark.parametrize("response", [_cp(1), _cp(0, "Failed to get the job queue.\n{}"), _cp(0, "{}")])
    def test_unreadable_queue_has_unknown_outcome(self, response) -> None:
        assert self._runner(lambda *_a, **_k: response).poll(self.HANDLE).status is SkyStatus.UNKNOWN

    @pytest.mark.parametrize("mode", [JobMode.SPOT, JobMode.ON_DEMAND])
    def test_autodown_or_missing_cluster_after_delayed_poll_does_not_relaunch(self, mode) -> None:
        chosen = replace(_spot_decision().chosen, mode=mode)

        class FixedJob(DynamicJob):
            def decide(self, state):
                return replace(_spot_decision(), chosen=chosen)

        clock = FakeClock(T0)
        launches = []
        polls = []

        def launch_fn(patched, **kwargs):
            launches.append(kwargs["cluster_name"])
            return 0

        def run_fn(cmd, **kwargs):
            assert cmd[1] == "queue"
            polls.append(clock())
            if len(polls) == 1:
                return _cp(0, json.dumps({cmd[-1]: [{
                    "job_id": 7, "status": "RUNNING", "submitted_at": T0.timestamp(),
                    "start_at": (T0 + timedelta(seconds=20)).timestamp(),
                }]}))
            return _cp(0, f"INFO: Fetching job queue for: {cmd[-1]}\nFailed to get the job queue.\n{{}}")

        dyn = FixedJob(JobSpec(gpu_type="T4", duration_hours=0.5), _constraints(1), _regions(), [])
        out = _loop(dyn, self._runner(run_fn, launch_fn), clock, poll_seconds=1200)
        assert len(launches) == 1
        assert polls[-1] == dyn.constraints.deadline_utc
        assert out.status == "unknown" and run_mod.observed_duration_hours(out.segments) is None
        assert out.segments == [(REGION, mode.value, T0 + timedelta(seconds=20), None)]
        assert DynamicEventType.PREEMPT not in _types(dyn)

    def test_launch_success_names_cluster_and_stops_reprompting(self) -> None:
        calls: list[dict] = []

        def launch_fn(patched, **kwargs):
            calls.append({"patched": patched, **kwargs})
            return 0

        runner = self._runner(lambda cmd, **k: _cp(0), launch_fn)
        h1 = runner.launch("us-west-2", JobMode.SPOT)
        h2 = runner.launch("us-east-1", JobMode.ON_DEMAND)

        assert h1 is not None and h1.cluster_name == "cs-abc-1"
        assert h2 is not None and h2.cluster_name == "cs-abc-2"
        assert calls[0]["patched"] == "yaml us-west-2 True"
        assert calls[1]["patched"] == "yaml us-east-1 False"
        assert calls[0]["detach"] and calls[0]["down"] and not calls[0]["managed"]
        assert calls[0]["yes"] is False and calls[1]["yes"] is True

    @pytest.mark.parametrize(
        "aws_code, status, retryable",
        [
            ("InsufficientInstanceCapacity", _cp(0, "Cluster 'cs-abc-1' not found.\n"), True),
            ("InsufficientInstanceCapacity", _cp(0, "cs-abc-1 AWS UP\n"), False),
            ("InsufficientInstanceCapacity", _cp(1), False),
            ("UnauthorizedOperation", _cp(0, "Cluster 'cs-abc-1' not found.\n"), False),
        ],
    )
    def test_launch_failure_requires_capacity_error_and_absence(
        self, aws_code, status, retryable,
    ) -> None:
        commands: list[list[str]] = []

        def run_fn(cmd, **k):
            commands.append(cmd)
            return status

        def launch_fn(patched, *, output_chunks, **kwargs):
            output_chunks.append(f"An error occurred ({aws_code}) when calling RunInstances.\n")
            output_chunks.append("Failed to provision all possible launchable resources.\n")
            return 1

        runner = self._runner(run_fn, launch_fn)
        if retryable:
            assert runner.launch(REGION, JobMode.SPOT) is None
        else:
            with pytest.raises(SkyLaunchUncertainError, match="cs-abc-1"):
                runner.launch(REGION, JobMode.SPOT)
        if aws_code == "InsufficientInstanceCapacity":
            assert commands == [["sky", "status", "--refresh", "cs-abc-1"]]
        else:
            assert commands == []


@pytest.mark.parametrize(("status", "duration_hours", "deadline_hours", "expected"), [
    (SkyStatus.SUCCEEDED, 1, 10, (0, "completed")),
    (SkyStatus.RUNNING, 10, 1, (1, "deadline_expired")),
])
def test_execute_dynamic_run_exit_codes(monkeypatch, status, duration_hours, deadline_hours, expected):
    monkeypatch.setattr(run_mod, "DynamicJob", ScriptedJob)
    clock = FakeClock(T0)
    outcome = run_mod._execute_dynamic_run(
        JobSpec(gpu_type="H100", duration_hours=duration_hours),
        _constraints(deadline_hours),
        _regions(),
        FakeRunner([True], [[status]]),  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        poll_seconds=900.0,
        idle_tick_hours=1.0,
        clock=clock,
        sleep=clock.sleep,
    )
    assert (outcome.exit_code, outcome.status) == expected


class TestBudgetVsDeadlineMessages:
    def _call(self, budget: float | None):
        job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=1.0)
        constraints = _constraints(8.0)
        constraints = replace(constraints, carbon_budget_kg=budget)
        return run_mod._pick_region_with_dynamic_plan(
            job, [], constraints, _regions(), effective_finish_by=T0 + timedelta(hours=8)
        )

    def test_budget_overrun_is_not_reported_as_infeasible_deadline(self, capsys) -> None:
        with pytest.raises(typer.Exit):
            self._call(1e-9)
        err = capsys.readouterr().err
        assert "exceeds the budget" in err
        assert "no feasible launch" not in err


def test_runtime_estimate_exhausted_does_not_complete_running_job() -> None:
    job = JobSpec(gpu_type="H100", duration_hours=0.25)
    dyn = ScriptedJob(job, _constraints(4.0), _regions(), [], simulate_preemption=False)
    runner = FakeRunner([True], [[SkyStatus.RUNNING, SkyStatus.RUNNING, SkyStatus.SUCCEEDED]])
    out = _loop(dyn, runner, FakeClock(T0))
    assert dyn.completed
    assert out.state.progress_hours > job.duration_hours
    assert out.handle is None
    assert runner.torn_down == runner.launched
    assert dyn.finalize(out.state).deadline_met


@pytest.mark.parametrize("missing", [None, "mapping", "response"])
def test_dynamic_post_run_totals_use_observed_mode_and_exclude_idle(monkeypatch, missing):
    from carbonsight_core.cloud.aws.prices import packaged_prices
    from carbonsight_core.estimator.power_model import expected_it_power_w
    from carbonsight_core.watttime import LB_TO_KG

    alternate = "eu-north-1"
    initial = _spot_decision()
    restart = replace(initial, chosen=replace(initial.chosen, region=alternate, mode=JobMode.ON_DEMAND))
    decisions = iter((initial, replace(initial, chosen=None), restart))

    class ScriptedRun(DynamicJob):
        def decide(self, state):
            return next(decisions)

    monkeypatch.setattr(run_mod, "DynamicJob", ScriptedRun)
    clock = FakeClock(T0)
    regions = _regions()
    regions.append(replace(
        regions[0], cloud_region=alternate,
        watttime_regions=[] if missing == "mapping" else [("SE", 1.0)],
    ))

    def historical(grid, start, end):
        if grid == "SE" and missing == "response":
            return []
        value = 100 if grid == "PACW" else 300
        return [
            {"point_time": (start + timedelta(minutes=5 * index)).isoformat(), "value": value}
            for index in range(int((end - start).total_seconds() // 300))
        ]

    job = JobSpec(gpu_type="T4", duration_hours=0.25)
    runner = FakeRunner([True, True], [[SkyStatus.PREEMPTED], [SkyStatus.SUCCEEDED]])
    runner.clock = clock
    outcome = run_mod._execute_dynamic_run(
        job, _constraints(8), regions, runner,
        SimpleNamespace(get_historical=historical),
        poll_seconds=900, idle_tick_hours=1, clock=clock, sleep=clock.sleep,
    )
    assert outcome.status == "completed"
    assert outcome.segments == [
        (REGION, "spot", T0, T0 + timedelta(minutes=15)),
        (alternate, "on_demand", T0 + timedelta(minutes=90), T0 + timedelta(minutes=105)),
    ]
    assert outcome.totals.duration_hours == 0.5
    assert outcome.totals.cost_usd == pytest.approx(
        0.25 * packaged_prices().hourly_usd(job, REGION, use_spot=True)
        + 0.25 * packaged_prices().hourly_usd(job, alternate, use_spot=False),
    )
    if missing:
        assert outcome.totals.co2_kg is None
    else:
        assert outcome.totals.co2_kg == pytest.approx(expected_it_power_w(job) / 1e6 * 0.25 * (100 + 300) * LB_TO_KG)
    assert job.duration_hours == 0.25


def test_dynamic_launch_crossing_deadline_keeps_segment_end_open():
    clock = FakeClock(T0)

    class SlowRunner(FakeRunner):
        def launch(self, region, mode):
            clock.sleep(3700)
            return super().launch(region, mode)

    job = JobSpec(gpu_type="T4", duration_hours=0.25)
    dyn = ScriptedJob(job, _constraints(1), _regions(), [], simulate_preemption=False)
    runner = SlowRunner([True], [[SkyStatus.RUNNING]])
    outcome = _loop(dyn, runner, clock)
    assert outcome.status == "deadline_expired"
    assert outcome.segments == [(REGION, "spot", T0 + timedelta(seconds=3700), None)]
    assert run_mod.observed_duration_hours(outcome.segments) is None


@pytest.mark.parametrize(("finish_offset", "expected"), [
    (-1, "completed"),
    (0, "completed"),
    (1, "deadline_expired"),
])
def test_cutoff_poll_uses_authoritative_start_and_finish(finish_offset, expected):
    clock = FakeClock(T0)
    constraints = _constraints(0.5)
    start = T0 + timedelta(minutes=2)
    end = constraints.deadline_utc + timedelta(seconds=finish_offset)

    class Runner(FakeRunner):
        def poll(self, handle):
            if clock() < constraints.deadline_utc:
                return SkyJobObservation(SkyStatus.RUNNING, start, None)
            clock.sleep(5)
            return SkyJobObservation(SkyStatus.SUCCEEDED, start, end)

    dyn = ScriptedJob(
        JobSpec(gpu_type="T4", duration_hours=0.25), constraints, _regions(), [], simulate_preemption=False,
    )
    runner = Runner([True], [])
    out = _loop(dyn, runner, clock, poll_seconds=1200)
    assert clock() == constraints.deadline_utc + timedelta(seconds=5)
    assert out.status == expected
    assert dyn.finalize(out.state).deadline_met is (expected == "completed")
    assert out.segments == [(REGION, "spot", start, end)]
    assert runner.torn_down == runner.launched


def test_deadline_cancellation_keeps_observed_window_and_failure_exit(monkeypatch):
    clock = FakeClock(T0)
    observation = SkyJobObservation(
        SkyStatus.CANCELLED, T0 + timedelta(minutes=1), T0 + timedelta(minutes=10),
    )
    monkeypatch.setattr(run_mod, "DynamicJob", ScriptedJob)
    runner = FakeRunner([True], [[observation]])
    out = run_mod._execute_dynamic_run(
        JobSpec(gpu_type="T4", duration_hours=1), _constraints(8), _regions(), runner, object(),
        poll_seconds=900, idle_tick_hours=1, clock=clock, sleep=clock.sleep,
    )
    assert out.status == "interrupted" and out.exit_code == 1
    assert out.totals.duration_hours == pytest.approx(9 / 60)
    assert len(runner.launched) == 1


@pytest.mark.parametrize("interrupt", ["idle", "cleanup", "planner_interrupt", "planner_failure", "estimator_failure", "estimator_interrupt"])
def test_dynamic_preserves_closed_segments_when_interrupted_or_estimation_fails(monkeypatch, interrupt):
    clock = FakeClock(T0)
    decision = _spot_decision()
    decisions = iter([decision, replace(decision, chosen=None)])

    class ScriptedRun(DynamicJob):
        def decide(self, state):
            return next(decisions)

        def advance_work(self, state, tick_hours, **kwargs):
            if kwargs.get("completed"):
                if interrupt == "planner_interrupt":
                    raise KeyboardInterrupt
                if interrupt == "planner_failure":
                    raise RuntimeError("planner unavailable")
            return super().advance_work(state, tick_hours, **kwargs)

    class Runner(FakeRunner):
        def teardown(self, handle):
            if interrupt == "cleanup":
                raise KeyboardInterrupt
            super().teardown(handle)

    def sleep(seconds):
        if interrupt == "idle" and seconds == 3600:
            raise KeyboardInterrupt
        clock.sleep(seconds)

    def estimate(*args, **kwargs):
        if interrupt == "estimator_interrupt":
            raise KeyboardInterrupt
        raise RuntimeError("estimator unavailable")

    monkeypatch.setattr(run_mod, "DynamicJob", ScriptedRun)
    if interrupt in {"estimator_failure", "estimator_interrupt"}:
        monkeypatch.setattr(run_mod.JobCarbonEstimator, "observed_totals", estimate)
    status = SkyStatus.PREEMPTED if interrupt == "idle" else SkyStatus.SUCCEEDED
    outcome = run_mod._execute_dynamic_run(
        JobSpec(gpu_type="T4", duration_hours=0.25), _constraints(8), _regions(),
        Runner([True], [[status]]), object(),
        poll_seconds=900, idle_tick_hours=1, clock=clock, sleep=sleep,
    )
    assert outcome.status == ("interrupted" if interrupt == "idle" else "completed")
    assert outcome.exit_code == (0 if interrupt in {"estimator_failure", "planner_failure"} else 130)
    assert outcome.segments == [(REGION, "spot", T0, T0 + timedelta(minutes=15))]
    assert run_mod.observed_duration_hours(outcome.segments) is not None and outcome.totals.duration_hours == 0.25
    assert outcome.totals.co2_kg is None
    if interrupt in {"estimator_failure", "estimator_interrupt"}:
        assert outcome.totals.cost_usd is None
    else:
        assert outcome.totals.cost_usd > 0
    assert (outcome.handle is not None) is (interrupt in {"cleanup", "planner_interrupt"})


def test_slow_selection_cannot_submit_at_cutoff():
    clock = FakeClock(T0)

    class SlowSelection(ScriptedJob):
        def decide(self, state):
            clock.sleep(3600)
            return _spot_decision()

    dyn = SlowSelection(JobSpec(gpu_type="T4", duration_hours=.25), _constraints(1), _regions(), [])
    runner = FakeRunner([], [])
    outcome = _loop(dyn, runner, clock)
    assert outcome.status == "deadline_expired"
    assert not runner.launched


def test_interrupted_provisioning_retains_attempted_cluster(monkeypatch, capsys):
    clock = FakeClock(T0)

    def launch(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_mod, "DynamicJob", ScriptedJob)
    runner = SkyRunner(lambda *a: "", cwd=None, run_id="interrupted", launch_fn=launch)
    outcome = run_mod._execute_dynamic_run(
        JobSpec(gpu_type="T4", duration_hours=.25), _constraints(1), _regions(), runner, object(),
        poll_seconds=60, idle_tick_hours=.25, clock=clock, sleep=clock.sleep,
    )
    assert outcome.status == "interrupted" and outcome.exit_code == 130
    assert outcome.segments == [(REGION, "spot", None, None)]
    assert "sky down cs-interrupted-1" in capsys.readouterr().err


@pytest.mark.parametrize("records", [
    [{"job_id": 1, "status": "RUNNING"}, {"job_id": 2, "status": "SUCCEEDED"}],
    [{"job_id": True, "status": "SUCCEEDED"}],
    [{"job_id": 0, "status": "SUCCEEDED"}],
    [{"job_id": 1, "status": "training said SUCCEEDED"}],
    ["SUCCEEDED"],
])
def test_queue_does_not_bind_ambiguous_or_malformed_jobs(records):
    handle = SkyHandle("target", REGION, JobMode.SPOT)
    runner = SkyRunner(
        lambda *a: "", cwd=None, run_id="test",
        run_fn=lambda *a, **kw: _cp(0, "SUCCEEDED\n" + json.dumps({"target": records})),
    )
    assert runner.poll(handle).status is SkyStatus.UNKNOWN
    assert handle.job_id is None


@pytest.mark.parametrize("start, end, expected", [
    (-1, 0, (None, None)),
    (float("nan"), float("inf"), (None, None)),
    (T0.timestamp() + 10, T0.timestamp(), (T0 + timedelta(seconds=10), T0)),
])
def test_queue_timestamp_sentinels_and_reversed_bounds(start, end, expected):
    handle = SkyHandle("target", REGION, JobMode.SPOT)
    runner = SkyRunner(
        lambda *a: "", cwd=None, run_id="test",
        run_fn=lambda *a, **kw: _cp(0, json.dumps({"target": [{
            "job_id": 1, "status": "SUCCEEDED", "submitted_at": T0.timestamp(), "start_at": start, "end_at": end,
        }]})),
    )
    observation = runner.poll(handle)
    assert (observation.start, observation.end) == expected


def test_pending_setup_at_cutoff_never_gets_submission_as_task_start():
    clock = FakeClock(T0)
    dyn = ScriptedJob(JobSpec(gpu_type="T4", duration_hours=.25), _constraints(1), _regions(), [])
    runner = FakeRunner([True], [[SkyJobObservation(SkyStatus.RUNNING, None, None)]])
    outcome = _loop(dyn, runner, clock)
    assert outcome.status == "deadline_expired"
    assert outcome.segments == [(REGION, "spot", None, None)]


@pytest.mark.parametrize(("start_min", "end_min"), [(-1, 20), (1, 20), (3, 20), (2, 1), (2, 31)])
def test_invalid_cutoff_success_cannot_replace_cached_task_start(start_min, end_min):
    clock = FakeClock(T0)
    valid_start = T0 + timedelta(minutes=2)
    runner = FakeRunner([True], [[
        SkyJobObservation(SkyStatus.RUNNING, valid_start, None),
        SkyJobObservation(
            SkyStatus.SUCCEEDED,
            T0 + timedelta(minutes=start_min),
            T0 + timedelta(minutes=end_min),
        ),
    ]])
    dyn = ScriptedJob(
        JobSpec(gpu_type="T4", duration_hours=.25), _constraints(.5), _regions(), [], simulate_preemption=False,
    )
    outcome = _loop(dyn, runner, clock)
    assert outcome.status == "unknown"
    assert outcome.segments == [(REGION, "spot", valid_start, None)]
    assert len(runner.launched) == 1
    assert not runner.torn_down


def test_spot_history_uses_observed_provisioning_time_before_preemption():
    clock = FakeClock(T0)
    observed = []
    dyn = ScriptedJob(
        JobSpec(gpu_type="T4", duration_hours=.25), _constraints(2, cold_start_hours=.5), _regions(), [],
        simulate_preemption=False, on_observation=lambda region, obs: observed.append(obs),
    )

    class Runner(FakeRunner):
        def launch(self, region, mode):
            clock.sleep(60)
            return super().launch(region, mode)

    runner = Runner([True, True], [[SkyStatus.PREEMPTED], [SkyStatus.SUCCEEDED]])
    assert _loop(dyn, runner, clock).status == "completed"
    assert [(obs.source, obs.time_utc) for obs in observed] == [
        ("launch", T0 + timedelta(minutes=1)),
        ("preemption", T0 + timedelta(minutes=16)),
        ("launch", T0 + timedelta(minutes=32)),
    ]
    assert dyn.events[0].time_utc == T0 + timedelta(minutes=30)


@pytest.mark.parametrize(("status", "start_seconds", "expected_status", "expected_bounds"), [
    ("SUCCEEDED", 30, "unknown", (None, None)),
    ("SUCCEEDED", 90, "completed", (90, 120)),
    ("CANCELLED", None, "interrupted", (None, 120)),
])
def test_queue_uses_task_submission_and_preserves_pending_cancellation(
    status, start_seconds, expected_status, expected_bounds,
):
    clock = FakeClock(T0)

    def run_fn(cmd, **kwargs):
        if cmd[1] == "down":
            return _cp(0)
        assert cmd[1] == "queue"
        return _cp(0, json.dumps({cmd[-1]: [{
            "job_id": 7, "job_name": "training", "username": "tester", "user_hash": "1234abcd",
            "submitted_at": T0.timestamp() + 60,
            "start_at": T0.timestamp() + start_seconds if start_seconds is not None else None,
            "end_at": T0.timestamp() + 120,
            "status": status, "resources": "1x {T4:1}", "log_path": "sky_logs/job",
        }]}))

    runner = SkyRunner(
        lambda *_: "", cwd=None, run_id="test", run_fn=run_fn, launch_fn=lambda *a, **kw: 0,
    )
    job = JobSpec(gpu_type="T4", duration_hours=.25)
    out = run_mod._execute_dynamic_run(
        job, _constraints(.5), _regions(), runner, object(),
        poll_seconds=300, idle_tick_hours=1, clock=clock, sleep=clock.sleep,
    )
    bounds = tuple(T0 + timedelta(seconds=offset) if offset is not None else None for offset in expected_bounds)
    assert out.status == expected_status
    assert len(out.segments) == 1
    region, _, start, end = out.segments[0]
    assert region == REGION and (start, end) == bounds
    if start_seconds is None:
        assert out.totals == run_mod.ObservedTotals()


@pytest.mark.parametrize("finishes", [True, False])
def test_poll_that_crosses_cutoff_gets_one_final_observation(finishes):
    clock = FakeClock(T0)
    constraints = _constraints(.5)
    deadline = constraints.deadline_utc
    poll_starts = []
    start = T0 + timedelta(minutes=2)
    finish = deadline - timedelta(seconds=1)

    class Runner(FakeRunner):
        def poll(self, handle):
            poll_starts.append(clock())
            if len(poll_starts) == 1:
                clock.sleep(61)
            elif finishes:
                return SkyJobObservation(SkyStatus.SUCCEEDED, start, finish)
            return SkyJobObservation(SkyStatus.RUNNING, start, None)

    dyn = ScriptedJob(
        JobSpec(gpu_type="T4", duration_hours=.25), constraints, _regions(), [], simulate_preemption=False,
    )
    out = _loop(dyn, Runner([True], []), clock, poll_seconds=1740)
    assert poll_starts == [deadline - timedelta(minutes=1), deadline + timedelta(seconds=1)]
    assert out.status == ("completed" if finishes else "deadline_expired")
    assert out.segments == [(REGION, "spot", start, finish if finishes else None)]


@pytest.mark.parametrize("recovery_count", [0, 1])
def test_managed_job_matches_run_name_and_preserves_recovery_uncertainty(recovery_count):
    handle = SkyHandle("cs-owned", REGION, JobMode.SPOT)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs["timeout"] == 30
        row = {
            "job_id": 7, "job_name": "cs-owned", "status": "SUCCEEDED",
            "submitted_at": T0.timestamp(), "start_at": T0.timestamp() + 10,
            "end_at": T0.timestamp() + 100, "cloud": "AWS", "region": REGION,
            "recovery_count": recovery_count,
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps([
            dict(row, job_name="someone-else", job_id=8), row,
        ]))

    runner = SkyRunner(lambda *_: "", cwd=None, run_id="owned", run_fn=run)
    observation = runner.job(handle, managed=True)
    assert observation.status is SkyStatus.SUCCEEDED
    assert (observation.start is None) == bool(recovery_count)
    assert observation.end == T0 + timedelta(seconds=100)
    assert handle.job_id == 7 and handle.region == REGION
    assert commands[0][:3] == ["sky", "jobs", "queue"]


def test_status_query_timeout_leaves_job_unknown():
    handle = SkyHandle("cs-owned", REGION, JobMode.SPOT)

    def run(command, **kwargs):
        assert kwargs["timeout"] == 30
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    runner = SkyRunner(lambda *_: "", cwd=None, run_id="owned", run_fn=run)
    assert runner.poll(handle).status is SkyStatus.UNKNOWN
    assert handle.cluster_name == "cs-owned"


@pytest.mark.parametrize(("copy_hours", "progress"), [(0.0, 1.75), (1.5, 0.25), (4.0, 0.0)])
def test_copying_the_data_is_not_progress(copy_hours: float, progress: float) -> None:
    job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=8.0)
    [region] = _regions()
    region = replace(region, move=DataMove(0.0, copy_hours, 0.0))
    dyn = ScriptedJob(job, _constraints(40.0), [region], [], simulate_preemption=False)
    clock = FakeClock(T0)
    polls = [SkyStatus.RUNNING] * 7 + [SkyStatus.PREEMPTED]  # last seen running 1.75h after launch
    runner = FakeRunner([True, True], [polls, [SkyStatus.CANCELLED]])

    outcome = _loop(dyn, runner, clock)

    [preempted] = [e for e in dyn.events if e.event_type == DynamicEventType.PREEMPT]
    assert preempted.progress_hours == pytest.approx(progress)
    assert outcome.status == "interrupted"


def test_the_simulation_does_not_count_copy_time_as_progress() -> None:
    job = JobSpec(gpu_type="H100", gpu_count=1, duration_hours=2.0)
    [region] = _regions()
    dyn = DynamicJob(job, _constraints(20.0), [replace(region, move=DataMove(0.0, 4.0, 0.0))], [])
    state = dyn.launch_instance(dyn.make_initial_state(), _spot_decision())
    assert (state.now_utc, state.progress_hours) == (T0 + timedelta(hours=4), 0.0)
    assert dyn.advance_work(state, tick_hours=1.0).progress_hours == 1.0


def _saved_at(minutes: float):
    return lambda: LastSave(T0 + timedelta(minutes=minutes))


@pytest.mark.parametrize(("last_save", "kept_hours", "line"), [
    (_saved_at(21), 0.35, "Last save 24 min before the machine was lost"),
    (_saved_at(46), 0.75, "Last save 0 min"),
    (_saved_at(-60), 0.0, "No save since this machine started"),
    (lambda: LastSave(None), 0.0, "No save since this machine started"),
    (lambda: None, 0.25, "Could not read the checkpoint folder"),
    (None, 0.25, ""),
])
def test_a_reclaim_keeps_the_work_up_to_the_last_save(capsys, last_save, kept_hours, line) -> None:
    dyn = DynamicJob(
        JobSpec(gpu_type="H100", duration_hours=4.0), _constraints(24.0), _regions(), [],
        simulate_preemption=False, checkpointed=True,
    )
    clock = FakeClock(T0)
    polls = [SkyStatus.RUNNING, SkyStatus.RUNNING, SkyStatus.PREEMPTED]
    runner = FakeRunner([True, True], [polls, [SkyStatus.FAILED]])
    runner.clock = clock
    _loop(dyn, runner, clock, last_save=last_save)

    relaunch = [e for e in dyn.events if e.event_type == DynamicEventType.LAUNCH][1]
    assert relaunch.progress_hours == pytest.approx(kept_hours)
    assert line in capsys.readouterr().out


@pytest.mark.parametrize(("pages", "expected"), [
    ([[("run/", 0), ("run/a", 5), ("run/b", 9)]], LastSave(T0 + timedelta(minutes=9))),
    ([[("run/", 0)]], LastSave(None)),
    ([[("run/a", 1)], [("run/b", 7)]], LastSave(T0 + timedelta(minutes=7))),
    (None, None),
])
def test_last_save_is_the_newest_file_in_the_folder(monkeypatch, pages, expected) -> None:
    def list_objects_v2(**request):
        assert (request["Bucket"], request["Prefix"]) == ("bucket", "run/")
        index = int(request.get("ContinuationToken", 0))
        return {
            "Contents": [{"Key": k, "LastModified": T0 + timedelta(minutes=m)} for k, m in pages[index]],
            "IsTruncated": index + 1 < len(pages),
            "NextContinuationToken": str(index + 1),
        }

    reader = S3DataReader(http=Mock())
    monkeypatch.setattr(reader, "bucket_region", lambda bucket: "us-east-1")
    monkeypatch.setattr(reader, "_client", lambda *a: SimpleNamespace(list_objects_v2=list_objects_v2))
    assert reader.last_save("bucket", "run/") == expected


def test_a_listing_cut_short_is_unreadable(monkeypatch) -> None:
    contents = [{"Key": f"run/{i}", "LastModified": T0} for i in range(20_000)]
    reader = S3DataReader(http=Mock())
    monkeypatch.setattr(reader, "bucket_region", lambda bucket: "us-east-1")
    monkeypatch.setattr(reader, "_client", lambda *a: SimpleNamespace(list_objects_v2=lambda **k: {
        "Contents": contents, "IsTruncated": True, "NextContinuationToken": "x",
    }))
    assert reader.last_save("bucket", "run/") is None
