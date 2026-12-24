"""List recorded runs and their available evidence."""

import json
from pathlib import Path

import typer
from carbonsight_core.tracking import (
    LEGACY_STATUS,
    RunLedger,
    RunRecord,
    comparison_pair,
    summarize_runs,
    validated_baseline_carbon,
)
from rich.console import Console
from rich.table import Table
from rich.text import Text

from carbonsight_cli.commands.report import BENCHMARK_LABEL, COMPARISON_NOTE, savings_text
from carbonsight_cli.commands.run import _resolve_db_path


def format_value(value: float | None, unit: str) -> str:
    return f"{value:.2f} {unit}" if value is not None else "unavailable"


def gpu_shape(run: RunRecord) -> str:
    """GPUs per node, and the node count when the totals cover more than one."""
    nodes = json.loads(run.job_spec_json or "{}").get("num_nodes", 1)
    shape = f"{run.gpu_type} × {run.gpu_count}"
    return f"{shape} × {nodes} nodes" if nodes > 1 else shape


def run_history_table(runs: list[RunRecord]) -> Table:
    table = Table(title=f"Run History ({len(runs)})")
    for title in ("ID / Date", "Status", "Planned", "Execution estimate", "On-demand benchmark", "Estimated difference"):
        table.add_column(title)
    for run in runs:
        planned = "\n".join((
            f"{run.cloud_region or 'unavailable'}"
            + (f" · {'spot' if run.use_spot else 'on demand'}" if run.use_spot is not None else ""),
            f"{gpu_shape(run)} · {format_value(run.duration_hours, 'h')}",
            f"{format_value(run.estimated_co2_kg, 'kg')} / {format_value(run.estimated_cost_usd, 'USD')}",
        ))
        observed = "\n".join(filter(None, (
            (run.actual_region or "unavailable") + (f" · {run.actual_mode}" if run.actual_mode else ""),
            format_value(run.actual_duration_hours, "h"),
            run.actual_duration_basis if run.actual_duration_hours is not None else None,
            f"{format_value(run.actual_co2_kg, 'kg')} / {format_value(run.actual_cost_usd, 'USD')}",
        )))
        baseline_co2 = validated_baseline_carbon(run)
        baseline_cost = run.baseline_cost_usd
        baseline_basis = run.baseline_duration_basis
        if run.duration_hours is None and run.useful_duration_hours is not None:
            baseline_cost = run.observed_work_baseline_cost_usd
            baseline_basis = f"{format_value(run.useful_duration_hours, 'h')} observed work"
        baseline = "\n".join(filter(None, (
            run.baseline_region or "unavailable",
            run.baseline_instance_type,
            run.baseline_price_source,
            run.baseline_forecast_source,
            f"{format_value(baseline_co2, 'kg')} / {format_value(baseline_cost, 'USD')}",
            baseline_basis,
            format_value(run.baseline_hourly_usd, "USD/h") if run.baseline_hourly_usd is not None else None,
            run.baseline_detail,
        )))
        if run.status == LEGACY_STATUS:
            baseline = f"Legacy / unverified\n{baseline}"
        identity = f"{run.run_id}\n{run.created_utc:%Y-%m-%d %H:%M}"
        status = f"{run.status}\n{run.detail}" if run.detail else run.status
        savings = []
        for carbon, unit in ((True, "kg"), (False, "USD")):
            pair = comparison_pair(run, carbon=carbon)
            if pair is None:
                savings.append(f"{unit} unavailable")
            else:
                reference, actual = pair
                saved = reference - actual
                savings.append(savings_text(saved, 100 * saved / reference if reference else None, 1, unit))
        table.add_row(*(Text(cell) for cell in (identity, status, planned, observed, baseline, "\n".join(savings))))
    return table


def history_cmd(
    db_path: Path | None = typer.Option(
        None, "--db", help="SQLite DB path (default: ~/.carbonsight/runs.db).",
    ),
) -> None:
    """Show all recorded CarbonSight runs."""
    with RunLedger(_resolve_db_path(db_path)) as ledger:
        runs = ledger.all()
    if not runs:
        typer.echo("No runs recorded yet.")
        return
    summary = summarize_runs(runs)
    typer.echo(
        f"Runs tracked: {summary.n_runs} | Observed completed: {summary.n_completed} | "
        f"Carbon compared: {summary.n_carbon_compared} | Cost compared: {summary.n_cost_compared}"
    )
    typer.echo(BENCHMARK_LABEL)
    typer.echo(COMPARISON_NOTE)
    Console().print(run_history_table(runs))
