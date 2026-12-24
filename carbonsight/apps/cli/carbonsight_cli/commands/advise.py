"""carbonsight advise --yaml train.yaml [--explain] [--json]"""

import json
from pathlib import Path

import typer
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.watttime import WattTimeClient
from rich.console import Console
from rich.table import Table

from carbonsight_cli.commands.job_setup import (
    ensure_job_inputs,
    forecast_window_line,
    load_config,
    load_job_spec,
    load_prices,
    load_registry,
    rank_or_exit,
    require_watttime_login,
    resolve_preferences,
    resolve_registry_file,
)


def run_advise(
    yaml_path: Path,
    *,
    explain: bool = False,
    json_out: bool = False,
    registry_path: Path | None = None,
    max_cost_premium: float | None = None,
    gpu_util: float | None = None,
    nvidia_smi: bool = False,
    live_pricing: bool = False,
    static_pricing: bool = False,
    use_spot: bool | None = None,
    default_spot: bool = False,
) -> None:
    """Shared implementation for ``advise`` and ``train``."""
    ensure_job_inputs(yaml_path, gpu_util)

    job = load_job_spec(yaml_path, gpu_util=gpu_util, nvidia_smi=nvidia_smi)
    reg = load_registry(resolve_registry_file(registry_path))

    config = load_config(live_pricing=live_pricing, static_pricing=static_pricing)
    require_watttime_login(config)
    max_cost_premium, use_spot = resolve_preferences(
        config, max_cost_premium, use_spot, default_spot=default_spot,
    )

    watt_time = WattTimeClient(config)
    ranking = AwsRegionRankingService(
        reg, watt_time, prices=load_prices(config, job, reg, use_spot=use_spot),
    )

    request = RankingRequest(max_cost_premium=max_cost_premium)
    result = rank_or_exit(ranking, job, request, use_spot=use_spot)
    if not result.regions:
        typer.echo("No regions returned (check the registry).", err=True)
        raise typer.Exit(1)

    if json_out:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
        return

    costs = [row.expected_cost_usd for row in result.regions]
    min_cost = None if None in costs else min(costs)
    premium_pct = int(max_cost_premium * 100)
    table = Table(title=(
        "Greenest regions (cost unknown)" if min_cost is None
        else f"Greenest regions within {premium_pct}% of cheapest (${min_cost:.2f})"
    ))
    table.add_column("Region", style="cyan")
    table.add_column("IT CO2 mean (kg)" if job.has_duration_estimate else "IT CO2 (kg/h)", justify="right")
    table.add_column("IT CO2 p10-p90" if job.has_duration_estimate else "IT CO2 p10-p90 (kg/h)", justify="right")
    table.add_column("Cost (USD)" if job.has_duration_estimate else "Cost (USD/h)", justify="right")
    table.add_column("vs cheapest", justify="right")
    table.add_column("Confidence", justify="right")
    for row in result.regions:
        cost = premium = "unknown"
        if min_cost is not None:
            cost = f"${row.expected_cost_usd:.2f}"
            premium = f"+{(row.expected_cost_usd - min_cost) / min_cost * 100 if min_cost else 0.0:.0f}%"
        table.add_row(
            f"{row.cloud}/{row.cloud_region}",
            f"{row.expected_co2_kg_mean:.2f}" if row.carbon_available else "unknown",
            f"{row.expected_co2_kg_p10:.1f}-{row.expected_co2_kg_p90:.1f}" if row.carbon_available else "unknown",
            cost,
            premium,
            f"{row.mapping_confidence:.2f}",
        )
    Console().print(table)
    typer.echo(forecast_window_line(result.forecast_window))
    if min_cost is not None:
        typer.echo(f"Prices: {result.price_source}")

    hidden = sum(skipped.rule == "cost_ceiling" for skipped in result.excluded)
    if hidden:
        typer.echo(
            f"  {hidden} region(s) hidden — too expensive vs cheapest. Use --max-cost-premium to widen."
        )
    if explain:
        ceiling = (
            "not applied" if min_cost is None
            else f"${request.cost_ceiling_usd(min_cost):.2f} (+{premium_pct}% above cheapest)"
        )
        typer.echo(
            f"  Green rank: IT operational CO2 (live WattTime data; facility overhead excluded). "
            f"Cost ceiling: {ceiling}."
        )


def advise(
    yaml_path: Path = typer.Option(..., "--yaml", "-y", help="Path to SkyPilot-style job YAML"),
    explain: bool = typer.Option(False, "--explain", help="Show top drivers"),
    json_out: bool = typer.Option(False, "--json", help="Output machine-readable JSON"),
    registry_path: Path | None = typer.Option(None, "--registry", help="Path to mapping registry JSON"),
    max_cost_premium: float | None = typer.Option(
        None, "--max-cost-premium", min=0.0,
        help=(
            "How much extra cost (as a fraction) you'll tolerate for a greener region. "
            "Default 0.20 = up to 20%% above the cheapest region. "
            "Use 0.0 to see only the cheapest option; use 1.0 to always pick the greenest regardless of price."
        ),
    ),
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
    spot: bool | None = typer.Option(
        None,
        "--spot/--no-spot",
        help="Estimate cost at Spot prices (live, else 35%% of on-demand).",
    ),
) -> None:
    """Print regions ranked greenest-first, filtered to those within your cost tolerance."""
    run_advise(
        yaml_path,
        explain=explain,
        json_out=json_out,
        registry_path=registry_path,
        max_cost_premium=max_cost_premium,
        gpu_util=gpu_util,
        nvidia_smi=nvidia_smi,
        live_pricing=live_pricing,
        static_pricing=static_pricing,
        use_spot=spot,
    )


if __name__ == "__main__":
    typer.run(advise)
