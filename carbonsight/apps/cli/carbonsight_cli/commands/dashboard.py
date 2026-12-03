"""carbonsight dashboard — Rich terminal visualization of savings and checkpoint impact."""

from __future__ import annotations

import math
from pathlib import Path

import typer
from carbonsight_core.tracking import (
    LedgerSummary,
    RunLedger,
    RunRecord,
    summarize_runs,
)
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from carbonsight_cli.commands.history import run_history_table
from carbonsight_cli.commands.report import BENCHMARK_LABEL, COMPARISON_NOTE, savings_text
from carbonsight_cli.commands.run import _resolve_db_path

MEAN_SPOT_LIFETIME_HOURS = 4.0


def _preemption_prob(duration_hours: float) -> float:
    return 1.0 - math.exp(-duration_hours / MEAN_SPOT_LIFETIME_HOURS)


def _bar(value: float, max_val: float, width: int = 30) -> str:
    if max_val <= 0:
        return ""
    filled = round(max(0, value) / max_val * width)
    return "█" * filled + "░" * (width - filled)


def _summary_panel(summary: LedgerSummary) -> Panel:
    header = Table.grid(padding=(0, 4))
    for _ in range(3):
        header.add_column(justify="center")
    header.add_row("EST. CARBON DIFFERENCE", "EST. COST DIFFERENCE", "TRACKED")
    carbon = savings_text(summary.total_co2_saved_kg, summary.co2_saved_pct, summary.n_carbon_compared, "kg")
    cost = savings_text(summary.total_cost_saved_usd, summary.cost_saved_pct, summary.n_cost_compared, "USD")
    header.add_row(
        f"{carbon}\n{summary.n_carbon_compared}/{summary.n_completed} compared",
        f"{cost}\n{summary.n_cost_compared}/{summary.n_completed} compared",
        f"{summary.n_runs} runs\n{summary.n_completed} observed completed",
    )
    return Panel(header, title="CarbonSight Dashboard", border_style="green")


def _checkpoint_panel(runs: list[RunRecord]) -> Panel | None:
    spot_runs = [
        r for r in runs if r.use_spot and r.duration_hours is not None
        and r.estimated_co2_kg is not None and r.estimated_cost_usd is not None
    ]
    if not spot_runs:
        return None

    total_hours = sum(r.duration_hours for r in spot_runs)
    expected_preemptions = sum(_preemption_prob(r.duration_hours) for r in spot_runs)

    wasted_h_no_ckpt = sum(
        r.duration_hours * 0.5 * _preemption_prob(r.duration_hours) for r in spot_runs
    )
    wasted_co2_no_ckpt = sum(
        r.estimated_co2_kg * 0.5 * _preemption_prob(r.duration_hours) for r in spot_runs
    )
    wasted_cost_no_ckpt = sum(
        r.estimated_cost_usd * 0.5 * _preemption_prob(r.duration_hours) for r in spot_runs
    )

    ckpt_loss_per = 10.0 / 60.0
    wasted_h_with_ckpt = expected_preemptions * ckpt_loss_per

    saved_h = max(0, wasted_h_no_ckpt - wasted_h_with_ckpt)

    tbl = Table(box=None, show_header=False, padding=(0, 2))
    tbl.add_column(style="dim", min_width=28)
    tbl.add_column(style="bold", min_width=18)
    tbl.add_column(style="dim")

    tbl.add_row("Spot runs", f"{len(spot_runs)}", f"{total_hours:.1f}h total compute")
    tbl.add_row(
        "Expected preemptions",
        f"{expected_preemptions:.1f}",
        "Assumed 1 per 4h of spot runtime",
    )
    tbl.add_row("")
    tbl.add_row(
        "[red]Without checkpointing[/red]",
        f"[red]{wasted_h_no_ckpt:.1f}h wasted[/red]",
        f"[red]{wasted_co2_no_ckpt:.1f} kg CO2 / ${wasted_cost_no_ckpt:.0f}[/red]",
    )
    tbl.add_row(
        "[green]With checkpointing[/green]",
        f"[green]{wasted_h_with_ckpt:.1f}h wasted[/green]",
        "[green]~10 min lost per preemption[/green]",
    )
    tbl.add_row("")

    co2_preserved = wasted_co2_no_ckpt * (1 - wasted_h_with_ckpt / wasted_h_no_ckpt) if wasted_h_no_ckpt else 0
    tbl.add_row(
        "[bold]Modeled reduction[/bold]",
        f"[bold green]{saved_h:.1f}h less compute[/bold green]",
        f"[bold green]{co2_preserved:.1f} kg less estimated CO2[/bold green]",
    )

    return Panel(tbl, title="[bold]Illustrative checkpoint scenario[/bold]", border_style="magenta")


def _carbon_bars(summary: LedgerSummary) -> Panel:
    if not summary.n_carbon_compared:
        return Panel("On-demand benchmark comparison unavailable", title="Carbon Comparison")
    max_val = max(summary.total_baseline_co2_kg, summary.total_estimated_co2_kg, 0.01)
    lines = [
        f"On-demand benchmark  {_bar(summary.total_baseline_co2_kg, max_val)}"
        f"  {summary.total_baseline_co2_kg:.2f} kg",
        f"Execution estimate            {_bar(summary.total_estimated_co2_kg, max_val)}"
        f"  {summary.total_estimated_co2_kg:.2f} kg",
    ]
    return Panel(Text("\n".join(lines)), title="Carbon Comparison", border_style="blue")


def _regional_savings(runs: list[RunRecord]) -> Table | None:
    by_region: dict[str, list[RunRecord]] = {}
    for run in runs:
        if run.status == "completed":
            by_region.setdefault(run.actual_region or "Placement unavailable", []).append(run)
    if not by_region:
        return None
    table = Table("Observed placement", "Est. carbon difference", "Est. cost difference", title="Estimated differences by placement")
    for region, rows in sorted(by_region.items()):
        s = summarize_runs(rows)
        carbon = savings_text(s.total_co2_saved_kg, s.co2_saved_pct, s.n_carbon_compared, "kg")
        cost = savings_text(s.total_cost_saved_usd, s.cost_saved_pct, s.n_cost_compared, "USD")
        table.add_row(
            Text(region),
            f"{carbon} ({s.n_carbon_compared}/{s.n_completed} compared)",
            f"{cost} ({s.n_cost_compared}/{s.n_completed} compared)",
        )
    return table


def dashboard_cmd(
    db_path: Path | None = typer.Option(
        None, "--db", help="SQLite DB path (default: ~/.carbonsight/runs.db).",
    ),
) -> None:
    """Visual dashboard of carbon/cost savings and checkpoint resilience impact."""
    console = Console()
    with RunLedger(_resolve_db_path(db_path)) as ledger:
        runs = ledger.all()
    summary = summarize_runs(runs)

    if not runs:
        console.print(Panel(
            "[dim]No runs recorded yet. Use [bold]carbonsight run[/bold] or "
            "[bold]carbonsight train --launch[/bold] to get started.[/dim]",
            title="CarbonSight Dashboard",
            border_style="dim",
        ))
        return

    console.print()
    console.print(Text(BENCHMARK_LABEL))
    console.print(Text(COMPARISON_NOTE))
    console.print(_summary_panel(summary))
    console.print()

    ckpt = _checkpoint_panel(runs)
    if ckpt:
        console.print(ckpt)
        console.print()

    console.print(_carbon_bars(summary))
    regional = _regional_savings(runs)
    if regional is not None:
        console.print(regional)
    console.print()
    console.print(run_history_table(runs))
    console.print()
