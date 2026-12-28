"""Print cumulative savings against the immediate on-demand baseline."""

from pathlib import Path

import typer
from carbonsight_core.tracking import RunLedger

from carbonsight_cli.commands.run import _resolve_db_path


def savings_text(saved: float, percent: float | None, count: int, unit: str) -> str:
    if not count:
        return "unavailable"
    pct = f"{percent:+.1f}%" if percent is not None else "percentage unavailable"
    return f"{saved:+.2f} {unit} ({pct})"


def report_cmd(
    db_path: Path | None = typer.Option(
        None, "--db", help="SQLite DB path (default: ~/.carbonsight/runs.db).",
    ),
) -> None:
    """Print estimated savings for comparable completed runs."""
    with RunLedger(_resolve_db_path(db_path)) as ledger:
        s = ledger.summary()
    if s.n_runs == 0:
        typer.echo("No runs recorded yet.")
        return

    typer.echo(f"Runs tracked: {s.n_runs} | Observed completed: {s.n_completed}")
    typer.echo("Immediate on-demand baseline")
    for label, unit, count, actual, base, saved, pct in (
        ("CO2", "kg", s.n_carbon_compared, s.total_estimated_co2_kg,
         s.total_baseline_co2_kg, s.total_co2_saved_kg, s.co2_saved_pct),
        ("Cost", "USD", s.n_cost_compared, s.total_estimated_cost_usd,
         s.total_baseline_cost_usd, s.total_cost_saved_usd, s.cost_saved_pct),
    ):
        values = f"{actual:.2f} {unit} observed vs {base:.2f} {unit} baseline | " if count else ""
        typer.echo(
            f"{label} ({count}/{s.n_completed} compared) | "
            f"{values}Savings {savings_text(saved, pct, count, unit)}"
        )
