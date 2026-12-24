"""Persistent run ledger backed by SQLite."""

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path

from carbonsight_core.estimator.carbon_model import (
    OBSERVED_EXECUTION_SEGMENTS,
    OBSERVED_TASK_WINDOW,
    JobCarbonEstimator,
    ObservedSegment,
    ObservedTotals,
    observed_duration_hours,
)
from carbonsight_core.models import JobSpec
from carbonsight_core.region_ranking import IMMEDIATE_BASELINE_POLICY, ImmediateBaseline

DECLARED_USEFUL_HOURS = "declared useful hours"
LEGACY_STATUS = "legacy/unverified"


@dataclass(slots=True)
class RunRecord:
    run_id: str
    created_utc: datetime
    cloud_region: str | None
    gpu_type: str
    gpu_count: int | float
    duration_hours: float | None
    use_spot: bool | None
    baseline_region: str | None
    estimated_co2_kg: float | None
    baseline_co2_kg: float | None
    estimated_cost_usd: float | None
    baseline_cost_usd: float | None
    actual_co2_kg: float | None = None
    actual_cost_usd: float | None = None
    status: str = LEGACY_STATUS
    baseline_policy: str = "legacy"
    baseline_carbon_available: bool = False
    baseline_cost_available: bool = False
    actual_duration_hours: float | None = None
    detail: str = ""
    baseline_instance_type: str | None = None
    baseline_mode: str | None = None
    baseline_hourly_usd: float | None = None
    baseline_price_source: str | None = None
    baseline_forecast_end_utc: datetime | None = None
    baseline_forecast_source: str | None = None
    baseline_duration_basis: str | None = None
    baseline_detail: str = ""
    actual_region: str | None = None
    actual_mode: str | None = None
    actual_duration_basis: str | None = None
    actual_segments: str | None = None
    baseline_forecast: str | None = None
    useful_duration_hours: float | None = None
    observed_work_baseline_co2_kg: float | None = None
    observed_work_baseline_cost_usd: float | None = None
    legacy_status: str | None = None
    job_spec_json: str | None = None
    checkpoint_uri: str | None = None


@dataclass(frozen=True, slots=True)
class MetricComparison:
    count: int
    actual: float
    baseline: float

    @property
    def saved(self) -> float:
        return self.baseline - self.actual

    @property
    def saved_pct(self) -> float | None:
        return 100 * self.saved / self.baseline if self.baseline else None


@dataclass(frozen=True, slots=True)
class LedgerSummary:
    n_runs: int
    total_estimated_co2_kg: float
    total_baseline_co2_kg: float
    total_co2_saved_kg: float
    co2_saved_pct: float | None
    total_estimated_cost_usd: float
    total_baseline_cost_usd: float
    total_cost_saved_usd: float
    cost_saved_pct: float | None
    n_completed: int = 0
    n_carbon_compared: int = 0
    n_cost_compared: int = 0


def comparison_pair(run: RunRecord, *, carbon: bool) -> tuple[float, float] | None:
    if (
        run.status != "completed" or run.baseline_policy != IMMEDIATE_BASELINE_POLICY
        or not run.baseline_region or run.baseline_mode != "on_demand" or not run.job_spec_json
        or not run.actual_region or not run.actual_duration_hours
        or run.actual_duration_basis not in {OBSERVED_TASK_WINDOW, OBSERVED_EXECUTION_SEGMENTS}
    ):
        return None
    if carbon:
        baseline = validated_baseline_carbon(run)
    elif run.baseline_duration_basis == DECLARED_USEFUL_HOURS and run.duration_hours:
        baseline = run.baseline_cost_usd if run.baseline_cost_available else None
    else:
        baseline = run.observed_work_baseline_cost_usd if run.useful_duration_hours else None
    actual = run.actual_co2_kg if carbon else run.actual_cost_usd
    if baseline is not None and actual is not None and isfinite(baseline) and isfinite(actual):
        return baseline, actual
    return None


def validated_baseline_carbon(run: RunRecord) -> float | None:
    if not run.baseline_carbon_available:
        return None
    if run.baseline_duration_basis == DECLARED_USEFUL_HOURS and run.duration_hours:
        return run.baseline_co2_kg
    return run.observed_work_baseline_co2_kg if run.useful_duration_hours else None


def _calculate_baseline_carbon(run: RunRecord, hours: float) -> float | None:
    if run.baseline_policy != IMMEDIATE_BASELINE_POLICY or run.baseline_forecast_source != "WattTime":
        return None
    try:
        end = run.created_utc + timedelta(hours=hours)
        if end <= run.baseline_forecast_end_utc:
            return JobCarbonEstimator.forecast_window_carbon(
                JobSpec.model_validate_json(run.job_spec_json), run.baseline_forecast, run.created_utc, end,
            )
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


def summarize_runs(runs: Sequence[RunRecord]) -> LedgerSummary:
    def summarize_metric(*, carbon: bool) -> MetricComparison:
        pairs = [pair for run in runs if (pair := comparison_pair(run, carbon=carbon)) is not None]
        return MetricComparison(len(pairs), sum(actual for _, actual in pairs), sum(base for base, _ in pairs))

    carbon = summarize_metric(carbon=True)
    cost = summarize_metric(carbon=False)
    return LedgerSummary(
        n_runs=len(runs),
        total_estimated_co2_kg=carbon.actual,
        total_baseline_co2_kg=carbon.baseline,
        total_co2_saved_kg=carbon.saved,
        co2_saved_pct=carbon.saved_pct,
        total_estimated_cost_usd=cost.actual,
        total_baseline_cost_usd=cost.baseline,
        total_cost_saved_usd=cost.saved,
        cost_saved_pct=cost.saved_pct,
        n_completed=sum(run.status == "completed" for run in runs),
        n_carbon_compared=carbon.count,
        n_cost_compared=cost.count,
    )


_COLUMNS = {
    "run_id": "TEXT PRIMARY KEY",
    "created_utc": "TEXT NOT NULL",
    "cloud_region": "TEXT",
    "gpu_type": "TEXT NOT NULL",
    "gpu_count": "INTEGER NOT NULL",
    "duration_hours": "REAL",
    "use_spot": "INTEGER",
    "baseline_region": "TEXT",
    "estimated_co2_kg": "REAL",
    "baseline_co2_kg": "REAL",
    "estimated_cost_usd": "REAL",
    "baseline_cost_usd": "REAL",
    "actual_co2_kg": "REAL",
    "actual_cost_usd": "REAL",
    "status": f"TEXT NOT NULL DEFAULT '{LEGACY_STATUS}'",
    "baseline_policy": "TEXT NOT NULL DEFAULT 'legacy'",
    "baseline_carbon_available": "INTEGER NOT NULL DEFAULT 0",
    "baseline_cost_available": "INTEGER NOT NULL DEFAULT 0",
    "actual_duration_hours": "REAL",
    "detail": "TEXT NOT NULL DEFAULT ''",
    "baseline_instance_type": "TEXT",
    "baseline_mode": "TEXT",
    "baseline_hourly_usd": "REAL",
    "baseline_price_source": "TEXT",
    "baseline_forecast_end_utc": "TEXT",
    "baseline_forecast_source": "TEXT",
    "baseline_duration_basis": "TEXT",
    "baseline_detail": "TEXT NOT NULL DEFAULT ''",
    "actual_region": "TEXT",
    "actual_mode": "TEXT",
    "actual_duration_basis": "TEXT",
    "actual_segments": "TEXT",
    "baseline_forecast": "TEXT",
    "useful_duration_hours": "REAL",
    "observed_work_baseline_co2_kg": "REAL",
    "observed_work_baseline_cost_usd": "REAL",
    "legacy_status": "TEXT",
    "job_spec_json": "TEXT",
    "checkpoint_uri": "TEXT",
}
_CREATE_TABLE = "CREATE TABLE runs (" + ", ".join(f"{name} {sql}" for name, sql in _COLUMNS.items()) + ")"
_DATE_FIELDS = ("created_utc", "baseline_forecast_end_utc")
_BOOL_FIELDS = ("use_spot", "baseline_carbon_available", "baseline_cost_available")


class RunLedger:
    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        try:
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                self._migrate()
        except BaseException:
            self.close()
            raise
        self._conn.row_factory = sqlite3.Row

    def _migrate(self) -> None:
        existing = {row[1]: row[3] for row in self._conn.execute("PRAGMA table_info(runs)")}
        if not existing:
            self._conn.execute(_CREATE_TABLE)
        elif (
            not _COLUMNS.keys() <= existing.keys()
            or any(existing[name] and "NOT NULL" not in sql for name, sql in _COLUMNS.items())
        ):
            self._conn.execute("ALTER TABLE runs RENAME TO old_runs")
            self._conn.execute(_CREATE_TABLE)
            shared = ", ".join(name for name in _COLUMNS if name in existing)
            self._conn.execute(f"INSERT INTO runs ({shared}) SELECT {shared} FROM old_runs")
            self._conn.execute(
                "UPDATE runs SET legacy_status = COALESCE(legacy_status, NULLIF(status, ?)), status = ? "
                "WHERE job_spec_json IS NULL",
                (LEGACY_STATUS, LEGACY_STATUS),
            )
            self._conn.execute("DROP TABLE old_runs")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def record(self, rec: RunRecord) -> None:
        values = {field.name: getattr(rec, field.name) for field in fields(rec)}
        if rec.baseline_carbon_available and rec.baseline_policy == IMMEDIATE_BASELINE_POLICY:
            values["baseline_co2_kg"] = (
                _calculate_baseline_carbon(rec, rec.duration_hours) if rec.duration_hours is not None else None
            )
            values["baseline_carbon_available"] = values["baseline_co2_kg"] is not None
        for name in _DATE_FIELDS:
            if values[name] is not None:
                values[name] = values[name].isoformat()
        names = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self._conn:
            self._conn.execute(f"INSERT INTO runs ({names}) VALUES ({placeholders})", tuple(values.values()))

    def start(
        self, run_id: str, job: JobSpec, baseline: ImmediateBaseline, *, checkpoint_uri: str | None = None,
    ) -> None:
        duration = job.duration_hours if job.has_duration_estimate else None
        self.record(RunRecord(
            run_id=run_id, created_utc=baseline.decision_utc, status="planning",
            gpu_type=job.gpu_type, gpu_count=job.gpu_count, duration_hours=duration,
            cloud_region=None, use_spot=None, estimated_co2_kg=None, estimated_cost_usd=None,
            baseline_region=baseline.region, baseline_mode=baseline.mode,
            baseline_policy=baseline.policy, baseline_instance_type=baseline.instance_type,
            baseline_hourly_usd=baseline.hourly_usd, baseline_price_source=baseline.price_source,
            baseline_forecast_end_utc=baseline.forecast_end_utc, baseline_forecast=baseline.forecast,
            baseline_forecast_source=baseline.forecast_source,
            baseline_co2_kg=baseline.co2_kg, baseline_cost_usd=baseline.cost_usd,
            baseline_carbon_available=baseline.co2_kg is not None,
            baseline_cost_available=baseline.cost_usd is not None,
            baseline_duration_basis=DECLARED_USEFUL_HOURS if duration is not None else None,
            baseline_detail=baseline.detail, job_spec_json=job.model_dump_json(exclude_unset=True),
            checkpoint_uri=checkpoint_uri,
        ))

    def plan(
        self, run_id: str, *, region: str, use_spot: bool,
        co2_kg: float | None, cost_usd: float | None,
    ) -> bool:
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE runs SET cloud_region=?, use_spot=?, estimated_co2_kg=?, "
                "estimated_cost_usd=?, status='running' WHERE run_id=? AND status='planning'",
                (region, use_spot, co2_kg, cost_usd, run_id),
            )
            return cursor.rowcount == 1

    def finish(
        self, run_id: str, *, status: str, detail: str = "",
        segments: Sequence[ObservedSegment] = (), totals: ObservedTotals = ObservedTotals(),
        duration_basis: str | None = None,
    ) -> bool:
        if status not in {"completed", "failed", "interrupted", "submitted", "unknown", "deadline_expired"}:
            raise ValueError("invalid terminal run status")
        hours = observed_duration_hours(segments)
        if hours is None or (duration_basis == OBSERVED_TASK_WINDOW and len(segments) != 1):
            duration_basis = None
        placements = [(region, mode) for region, mode, start, end in segments if start or end]
        regions = list(dict.fromkeys(region for region, _ in placements if region))
        modes = list(dict.fromkeys(mode for _, mode in placements))
        placement_complete = len(placements) == len(segments) and all(
            region and mode in {"spot", "on_demand"} for region, mode in placements
        )
        serialized = json.dumps([
            (region, mode, start.isoformat() if start else None, end.isoformat() if end else None)
            for region, mode, start, end in segments
        ]) if segments else None

        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            run = self.get(run_id)
            if (
                run is None or run.status not in {"planning", "running"}
                or (run.status == "planning" and status in {"completed", "submitted"})
            ):
                return False
            useful_hours = carbon = cost = None
            if (
                status == "completed" and run.duration_hours is None and hours is not None
                and placement_complete and len(segments) == 1 and duration_basis == OBSERVED_TASK_WINDOW
            ):
                useful_hours = hours
                if run.baseline_policy == IMMEDIATE_BASELINE_POLICY and run.job_spec_json:
                    if run.baseline_hourly_usd is not None:
                        cost = run.baseline_hourly_usd * hours
                    carbon = _calculate_baseline_carbon(run, hours)
            verified_totals = placement_complete and hours is not None and totals.duration_hours == hours
            self._conn.execute(
                "UPDATE runs SET status=?, detail=?, actual_region=?, actual_mode=?, "
                "actual_duration_hours=?, actual_duration_basis=?, actual_segments=?, "
                "actual_co2_kg=?, actual_cost_usd=?, useful_duration_hours=?, "
                "observed_work_baseline_co2_kg=?, observed_work_baseline_cost_usd=?, "
                "baseline_carbon_available=? WHERE run_id=?",
                (
                    status, detail, ", ".join(regions) or None,
                    modes[0] if len(modes) == 1 else ("mixed" if modes else None),
                    hours, duration_basis, serialized, totals.co2_kg if verified_totals else None,
                    totals.cost_usd if verified_totals else None, useful_hours, carbon, cost,
                    run.baseline_carbon_available or carbon is not None, run_id,
                ),
            )
            return True

    def _row_to_record(self, row: sqlite3.Row) -> RunRecord:
        values = {name: row[name] for name in _COLUMNS}
        for name in _DATE_FIELDS:
            if values[name] is not None:
                values[name] = datetime.fromisoformat(values[name])
        for name in _BOOL_FIELDS:
            if values[name] is not None:
                values[name] = bool(values[name])
        return RunRecord(**values)

    def get(self, run_id: str) -> RunRecord | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def all(self) -> list[RunRecord]:
        return [self._row_to_record(row) for row in self._conn.execute("SELECT * FROM runs ORDER BY created_utc")]

    def summary(self) -> LedgerSummary:
        return summarize_runs(self.all())
