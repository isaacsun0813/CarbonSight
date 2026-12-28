"""Tests for spot pricing, carbon-aware scheduling, and persistent run tracking."""

import json
import random
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from carbonsight_core.estimator.carbon_model import (
    OBSERVED_EXECUTION_SEGMENTS,
    OBSERVED_TASK_WINDOW,
    ObservedTotals,
    estimate_job_carbon_in_region,
    it_mwh,
)
from carbonsight_core.estimator.power_model import expected_it_power_w
from carbonsight_core.estimator.pricing import SPOT_PRICE_FRACTION, estimate_cost_usd
from carbonsight_core.models import JobSpec
from carbonsight_core.region_ranking import ImmediateBaseline
from carbonsight_core.scheduler import pick_lowest_carbon_start
from carbonsight_core.tracking import RunLedger, RunRecord, summarize_runs
from carbonsight_core.watttime import LB_TO_KG


def _make_job(gpu_type: str = "A100", gpu_count: int = 1, duration_hours: float = 1.0) -> JobSpec:
    return JobSpec(gpu_type=gpu_type, gpu_count=gpu_count, duration_hours=duration_hours)


def _mock_wt() -> MagicMock:
    wt = MagicMock()
    wt.get_forecast.side_effect = AssertionError("HTTP must not be called with moer_override")
    return wt


# ---------------------------------------------------------------------------
# A. Spot pricing
# ---------------------------------------------------------------------------


class TestSpotPricing:
    def test_spot_fraction_value(self) -> None:
        assert SPOT_PRICE_FRACTION == 0.35

    def test_on_demand_unchanged_by_default(self) -> None:
        cost = estimate_cost_usd("A100", 1, 1.0, "us-east-1")
        assert cost == pytest.approx(4.10, rel=0.01)

    def test_spot_is_fraction_of_on_demand(self) -> None:
        on_demand = estimate_cost_usd("A100", 1, 1.0, "us-east-1")
        spot = estimate_cost_usd("A100", 1, 1.0, "us-east-1", use_spot=True)
        assert spot == pytest.approx(on_demand * SPOT_PRICE_FRACTION, rel=0.001)

    def test_spot_false_equals_on_demand(self) -> None:
        a = estimate_cost_usd("A100", 1, 1.0, "eu-west-1")
        b = estimate_cost_usd("A100", 1, 1.0, "eu-west-1", use_spot=False)
        assert a == b

    def test_spot_threads_through_estimator(self) -> None:
        job = _make_job()
        on_demand = estimate_job_carbon_in_region(
            job, "aws", "us-east-1", [("PJM_DC", 1.0)], 0.9, _mock_wt(),
            moer_override=400.0, rng=random.Random(42),
        )
        spot = estimate_job_carbon_in_region(
            job, "aws", "us-east-1", [("PJM_DC", 1.0)], 0.9, _mock_wt(),
            moer_override=400.0, rng=random.Random(42), use_spot=True,
        )
        assert spot.expected_cost_usd == pytest.approx(
            on_demand.expected_cost_usd * SPOT_PRICE_FRACTION, rel=0.001,
        )
        assert spot.expected_co2_kg_mean == on_demand.expected_co2_kg_mean


# ---------------------------------------------------------------------------
# B. Carbon-aware scheduling
# ---------------------------------------------------------------------------

_T0 = datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC)


def _forecast(values: list[float], start: datetime = _T0, interval_min: int = 60) -> list[dict]:
    return [
        {"point_time": (start + timedelta(minutes=i * interval_min)).isoformat(), "value": v}
        for i, v in enumerate(values)
    ]


class TestScheduler:
    def test_empty_forecast_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            pick_lowest_carbon_start([], 1.0, 6.0)

    def test_negative_delay_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            pick_lowest_carbon_start(_forecast([400.0]), 1.0, -1.0)

    def test_zero_duration_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            pick_lowest_carbon_start(_forecast([400.0]), 0.0, 6.0)

    def test_single_point_immediate_start(self) -> None:
        sc = pick_lowest_carbon_start(_forecast([300.0]), 1.0, 6.0)
        assert sc.start_utc == _T0
        assert sc.delay_hours == pytest.approx(0.0)
        assert sc.moer_reduction_pct == pytest.approx(0.0)

    def test_picks_lowest_moer_window(self) -> None:
        pts = _forecast([500.0, 400.0, 200.0, 300.0])
        sc = pick_lowest_carbon_start(pts, 1.0, 3.0)
        assert sc.start_utc == _T0 + timedelta(hours=2)
        assert sc.delay_hours == pytest.approx(2.0)
        assert sc.window_moer_lb_per_mwh < sc.now_window_moer_lb_per_mwh

    def test_zero_delay_means_run_now(self) -> None:
        pts = _forecast([500.0, 200.0, 100.0])
        sc = pick_lowest_carbon_start(pts, 1.0, 0.0)
        assert sc.start_utc == _T0
        assert sc.delay_hours == pytest.approx(0.0)

    def test_ties_break_to_earliest(self) -> None:
        pts = _forecast([300.0, 300.0, 300.0])
        sc = pick_lowest_carbon_start(pts, 1.0, 2.0)
        assert sc.start_utc == _T0

    def test_reduction_percentage(self) -> None:
        pts = _forecast([400.0, 200.0, 200.0, 200.0])
        sc = pick_lowest_carbon_start(pts, 1.0, 3.0)
        assert sc.moer_reduction_pct > 0.0
        expected = (sc.now_window_moer_lb_per_mwh - sc.window_moer_lb_per_mwh) / sc.now_window_moer_lb_per_mwh * 100
        assert sc.moer_reduction_pct == pytest.approx(expected, rel=0.001)

    def test_respects_max_delay_boundary(self) -> None:
        # Best window is at hour 5, but max_delay=2 limits candidates to hours 0-2
        pts = _forecast([400.0, 350.0, 300.0, 250.0, 200.0, 100.0])
        sc = pick_lowest_carbon_start(pts, 1.0, 2.0)
        assert sc.delay_hours <= 2.0


# ---------------------------------------------------------------------------
# C. Persistent run tracking
# ---------------------------------------------------------------------------


def _sample_record(**overrides) -> RunRecord:
    defaults = dict(
        run_id="abc123",
        created_utc=datetime(2024, 6, 1, 12, 0, tzinfo=UTC),
        cloud_region="eu-north-1",
        gpu_type="A100",
        gpu_count=8,
        duration_hours=2.0,
        use_spot=True,
        baseline_region="us-east-1",
        estimated_co2_kg=1.5,
        baseline_co2_kg=3.0,
        estimated_cost_usd=50.0,
        baseline_cost_usd=65.6,
    )
    defaults.update(overrides)
    return RunRecord(**defaults)


class TestRunLedger:
    def test_empty_ledger_summary_all_zero(self, tmp_path: Path) -> None:
        ledger = RunLedger(tmp_path / "test.db")
        s = ledger.summary()
        assert s.n_runs == 0
        assert s.total_co2_saved_kg == 0.0
        assert s.co2_saved_pct is None

    def test_record_and_get(self, tmp_path: Path) -> None:
        ledger = RunLedger(tmp_path / "test.db")
        rec = _sample_record()
        ledger.record(rec)
        got = ledger.get("abc123")
        assert got is not None
        assert got.run_id == "abc123"
        assert got.cloud_region == "eu-north-1"
        assert got.use_spot is True
        assert got.actual_co2_kg is None

    def test_get_missing_returns_none(self, tmp_path: Path) -> None:
        ledger = RunLedger(tmp_path / "test.db")
        assert ledger.get("nope") is None

    def test_all_returns_oldest_first(self, tmp_path: Path) -> None:
        ledger = RunLedger(tmp_path / "test.db")
        ledger.record(_sample_record(
            run_id="b", created_utc=datetime(2024, 6, 2, tzinfo=UTC),
        ))
        ledger.record(_sample_record(
            run_id="a", created_utc=datetime(2024, 6, 1, tzinfo=UTC),
        ))
        runs = ledger.all()
        assert [r.run_id for r in runs] == ["a", "b"]

    def test_summary_excludes_legacy_estimates(self, tmp_path: Path) -> None:
        ledger = RunLedger(tmp_path / "test.db")
        ledger.record(_sample_record(
            run_id="r1",
            estimated_co2_kg=1.0, baseline_co2_kg=2.0,
            estimated_cost_usd=50.0, baseline_cost_usd=100.0,
        ))
        ledger.record(_sample_record(
            run_id="r2",
            estimated_co2_kg=1.5, baseline_co2_kg=3.0,
            estimated_cost_usd=30.0, baseline_cost_usd=60.0,
        ))
        s = ledger.summary()
        assert s.n_runs == 2
        assert s.n_completed == s.n_carbon_compared == s.n_cost_compared == 0
        assert s.co2_saved_pct is s.cost_saved_pct is None

    def test_summary_zero_baseline_no_division_error(self, tmp_path: Path) -> None:
        ledger = RunLedger(tmp_path / "test.db")
        ledger.record(_sample_record(
            run_id="r1",
            estimated_co2_kg=0.0, baseline_co2_kg=0.0,
            estimated_cost_usd=0.0, baseline_cost_usd=0.0,
        ))
        s = ledger.summary()
        assert s.co2_saved_pct is None
        assert s.cost_saved_pct is None

    def test_persistence_across_instances(self, tmp_path: Path) -> None:
        db = tmp_path / "persist.db"
        RunLedger(db).record(_sample_record())
        got = RunLedger(db).get("abc123")
        assert got is not None
        assert got.cloud_region == "eu-north-1"

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        db = tmp_path / "deep" / "nested" / "runs.db"
        ledger = RunLedger(db)
        ledger.record(_sample_record())
        assert db.exists()


@pytest.mark.parametrize("draft", [False, True])
def test_migrates_original_and_draft_rows_and_keeps_spot_observations(tmp_path, draft):
    path = tmp_path / "migration.db"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE runs(
                gpu_count INTEGER NOT NULL, run_id TEXT PRIMARY KEY, created_utc TEXT NOT NULL,
                cloud_region TEXT NOT NULL, gpu_type TEXT NOT NULL, duration_hours REAL NOT NULL,
                use_spot INTEGER NOT NULL, baseline_region TEXT NOT NULL,
                estimated_co2_kg REAL NOT NULL, baseline_co2_kg REAL NOT NULL,
                estimated_cost_usd REAL NOT NULL, baseline_cost_usd REAL NOT NULL,
                actual_co2_kg REAL, actual_cost_usd REAL
            );
            INSERT INTO runs VALUES (8, 'old', '2024-06-01T12:00:00+00:00', 'eu-north-1',
                                     'A100', 2, 1, 'us-east-1', 1.5, 3, 50, 65.6, 2, 55);
        """)
        if draft:
            conn.executescript("""
                ALTER TABLE runs ADD COLUMN status TEXT NOT NULL DEFAULT 'completed';
                ALTER TABLE runs ADD COLUMN baseline_policy TEXT NOT NULL DEFAULT 'immediate_ondemand';
                ALTER TABLE runs ADD COLUMN baseline_carbon_available INTEGER NOT NULL DEFAULT 1;
                ALTER TABLE runs ADD COLUMN baseline_cost_available INTEGER NOT NULL DEFAULT 1;
                ALTER TABLE runs ADD COLUMN actual_duration_hours REAL DEFAULT 2;
                ALTER TABLE runs ADD COLUMN detail TEXT NOT NULL DEFAULT 'draft value';
            """)
    from carbonsight_core.spot_history import SpotObservationStore, StoredObservation

    store = SpotObservationStore(path)
    observed = StoredObservation(datetime(2024, 6, 1, tzinfo=UTC), "eu-north-1", "p4d.24xlarge", True, "launch")
    store.add(observed)
    store.close()
    for _ in range(2):
        with RunLedger(path) as ledger:
            old = ledger.get("old")
            assert old.status == "legacy/unverified"
            assert old.created_utc == datetime(2024, 6, 1, 12, tzinfo=UTC)
            assert old.gpu_count == 8 and old.actual_cost_usd == 55 and old.estimated_co2_kg == 1.5
            assert old.detail == ("draft value" if draft else "")
            assert old.legacy_status == ("completed" if draft else None)
            assert ledger.summary().n_cost_compared == 0
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM spot_observations").fetchone() == (1,)
        columns = {row[1]: row[3] for row in conn.execute("PRAGMA table_info(runs)")}
        assert not any(columns[name] for name in (
            "estimated_cost_usd", "baseline_cost_usd", "estimated_co2_kg", "baseline_co2_kg",
        ))


def test_finalization_keeps_frozen_baseline_and_first_terminal_evidence(tmp_path):
    path = tmp_path / "runs.db"
    when = datetime(2026, 1, 1, tzinfo=UTC)
    job = JobSpec(gpu_type="T4", duration_hours=2)
    baseline = ImmediateBaseline(when, region="us-east-1", hourly_usd=.53, cost_usd=1.06)
    with RunLedger(path) as ledger:
        ledger.start("run", job, baseline)
        with pytest.raises(sqlite3.IntegrityError):
            ledger.start("run", job, baseline)
    with RunLedger(path) as ledger:
        assert not ledger.finish("run", status="completed")
        assert ledger.plan("run", region="eu-west-1", use_spot=True, co2_kg=1, cost_usd=50)
        assert ledger.finish(
            "run", status="completed", segments=[("eu-north-1", "spot", when, when + timedelta(hours=2))],
            totals=ObservedTotals(2, 51), duration_basis=OBSERVED_TASK_WINDOW,
        )
        assert not ledger.finish("run", status="failed")
        assert not ledger.finish("missing", status="completed")
        assert not ledger.plan("run", region="us-west-2", use_spot=False, co2_kg=99, cost_usd=99)
        [row] = ledger.all()
    assert (row.status, row.cloud_region, row.actual_region, row.actual_cost_usd) == (
        "completed", "eu-west-1", "eu-north-1", 51,
    )
    assert (row.run_id, row.baseline_region, row.baseline_hourly_usd) == ("run", "us-east-1", .53)
    assert json.loads(row.actual_segments)[0][:2] == ["eu-north-1", "spot"]


def test_summary_pairs_each_metric_and_keeps_negative_savings(tmp_path, monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    job = JobSpec(gpu_type="T4", duration_hours=2)
    segments = [("eu-north-1", "spot", start, start + timedelta(hours=2))]
    with RunLedger(tmp_path / "runs.db") as ledger:
        for status in ("legacy/unverified", "submitted", "running", "failed", "deadline_expired"):
            ledger.record(_sample_record(run_id=status, status=status))

        def complete(run_id, base_carbon, base_cost, carbon, cost, basis):
            moer = base_carbon / (it_mwh(expected_it_power_w(job), 2) * LB_TO_KG)
            grid = ["PJM", 1, 7200, [{"point_time": start.isoformat(), "value": moer}], start.isoformat()]
            ledger.start(run_id, job, ImmediateBaseline(
                start, region="us-east-1", co2_kg=base_carbon + 123, cost_usd=base_cost,
                forecast_source="WattTime", forecast=json.dumps([grid]), forecast_end_utc=segments[0][3],
            ))
            ledger.plan(run_id, region="eu-north-1", use_spot=True, co2_kg=1, cost_usd=2)
            ledger.finish(
                run_id, status="completed", segments=segments,
                totals=ObservedTotals(2, cost, carbon), duration_basis=basis,
            )

        complete("cost", 3, 100, None, 60, OBSERVED_EXECUTION_SEGMENTS)
        complete("carbon", 0, 65, 2, None, OBSERVED_TASK_WINDOW)
        assert ledger.summary().co2_saved_pct is None
        complete("both", 3, 10, 4, 80, OBSERVED_EXECUTION_SEGMENTS)
        complete("no comparison", 3, 65, 4, 70, "foreground command elapsed")
        monkeypatch.setattr(
            "carbonsight_core.estimator.carbon_model.expected_it_power_w", lambda job: 1e9,
        )
        s = ledger.summary()
    assert (s.n_runs, s.n_completed, s.n_carbon_compared, s.n_cost_compared) == (9, 4, 2, 2)
    assert (s.total_baseline_co2_kg, s.total_estimated_co2_kg) == pytest.approx((3, 6))
    assert (s.total_baseline_cost_usd, s.total_estimated_cost_usd) == (110, 140)
    assert s.total_co2_saved_kg == pytest.approx(-3)
    assert s.co2_saved_pct == pytest.approx(-100)
    assert s.total_cost_saved_usd == -30
    assert s.cost_saved_pct == pytest.approx(-100 * 30 / 110)


@pytest.mark.parametrize(("restart", "hours", "issuance"), [
    (False, .5, "on_time"),
    (False, 2, "on_time"),
    (True, .5, "on_time"),
    (True, 2, "on_time"),
    (False, .5, "missing"),
    (False, .5, "late"),
    (False, .5, "missing_period"),
    (False, .5, "missing_coverage"),
])
def test_unknown_duration_uses_single_observed_window_and_frozen_inputs(tmp_path, monkeypatch, restart, hours, issuance):
    when = datetime(2026, 1, 1, tzinfo=UTC)
    job = JobSpec(gpu_type="T4")
    point_time = when + timedelta(minutes=1) if issuance == "missing_coverage" else when
    period = None if issuance == "missing_period" else 3600
    grid = ["PJM", 1, period, [{"point_time": point_time.isoformat(), "value": 100}]]
    if issuance != "missing":
        issued = when + timedelta(seconds=1) if issuance == "late" else when
        grid.append(issued.isoformat())
    baseline = ImmediateBaseline(
        when, region="us-east-1", hourly_usd=.53, forecast_end_utc=when + timedelta(hours=1),
        forecast_source="WattTime", forecast=json.dumps([grid]),
    )
    segments = [("eu-north-1", "spot", when, when + timedelta(hours=hours))]
    if restart:
        segments.insert(0, ("us-west-2", "spot", when - timedelta(hours=1), when - timedelta(minutes=30)))
    with RunLedger(tmp_path / "runs.db") as ledger:
        ledger.start("run", job, baseline)
        ledger.plan("run", region="eu-north-1", use_spot=True, co2_kg=None, cost_usd=None)
        ledger.finish(
            "run", status="completed", duration_basis=OBSERVED_TASK_WINDOW,
            totals=ObservedTotals(hours + (0.5 if restart else 0), .1, .01), segments=segments,
        )
        row = ledger.get("run")
        monkeypatch.setattr(
            "carbonsight_core.estimator.carbon_model.expected_it_power_w", lambda job: 1e9,
        )
        summary = ledger.summary()
    assert row.duration_hours is row.baseline_co2_kg is row.baseline_cost_usd is None
    eligible = not restart and hours <= 1 and issuance == "on_time"
    assert (summary.n_cost_compared, summary.n_carbon_compared) == (int(not restart), int(eligible))
    assert (row.observed_work_baseline_co2_kg is not None) is eligible
    assert row.useful_duration_hours == (None if restart else hours)
    if not eligible:
        row.observed_work_baseline_co2_kg = .01
        assert summarize_runs([row]).n_carbon_compared == 0
