"""carbonsight advise --yaml train.yaml [--explain] [--json]"""

import json
from pathlib import Path

import typer
import yaml
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.models import JobSpec, RegionRanking
from rich.console import Console
from rich.table import Table

from carbonsight_cli.commands.job_setup import (
    build_ranking_service,
    forecast_window_line,
    load_config,
    load_job_spec,
    load_prices,
    load_registry,
    premium_is_explicit,
    rank_or_exit,
    resolve_job_data,
    resolve_preferences,
    resolve_registry_file,
    uses_hosted_rankings,
)


def print_ranking(
    result: RegionRanking, job: JobSpec, max_cost_premium: float, *,
    title: str | None = None, premium_hint: str = "", use_spot: bool = False,
) -> float | None:
    """Print the table and the lines under it; return the cheapest cost, or None if one is unknown."""
    costs = [row.expected_cost_usd for row in result.regions]
    min_cost = None if None in costs else min(costs)
    premium_pct = int(max_cost_premium * 100)
    table = Table(title=title or (
        "Greenest regions (cost unknown)" if min_cost is None
        else f"Greenest Spot regions that cost less than on-demand (cheapest ${min_cost:.2f})" if use_spot
        else f"Greenest regions within {premium_pct}% of cheapest (${min_cost:.2f})"
    ))
    # Cut short, us-west-1 and us-west-2 look the same.
    table.add_column("Region", style="cyan", no_wrap=True, min_width=len("aws/ap-southeast-1"))
    table.add_column("IT CO2 mean (kg)" if job.has_duration_estimate else "IT CO2 (kg/h)", justify="right")
    table.add_column("IT CO2 p10-p90" if job.has_duration_estimate else "IT CO2 p10-p90 (kg/h)", justify="right")
    table.add_column("Cost (USD)" if job.has_duration_estimate else "Cost (USD/h)", justify="right")
    table.add_column("vs cheapest", justify="right")
    if job.data:
        table.add_column("Data move (USD)", justify="right")
    table.add_column("Confidence", justify="right")
    for row in result.regions:
        cost = premium = "unknown"
        if min_cost is not None:
            cost = f"${row.expected_cost_usd:.2f}"
            premium = f"+{(row.expected_cost_usd - min_cost) / min_cost * 100 if min_cost else 0.0:.0f}%"
        move = []
        if job.data:
            move = ["unknown" if row.transfer_cost_usd is None else f"${row.transfer_cost_usd:.2f}"]
        table.add_row(
            f"{row.cloud}/{row.cloud_region}",
            f"{row.expected_co2_kg_mean:.2f}" if row.carbon_available else "unknown",
            f"{row.expected_co2_kg_p10:.1f}-{row.expected_co2_kg_p90:.1f}" if row.carbon_available else "unknown",
            cost,
            premium,
            *move,
            f"{row.mapping_confidence:.2f}",
        )
    Console().print(table)
    typer.echo(forecast_window_line(result.forecast_window))
    if min_cost is not None:
        typer.echo(f"Prices: {result.price_source}")

    hidden = sum(skipped.rule == "cost_ceiling" for skipped in result.excluded)
    if hidden:
        typer.echo(
            f"  {hidden} region(s) hidden — too expensive.{premium_hint}"
        )
    return min_cost


def run_advise(
    yaml_path: Path,
    *,
    explain: bool = False,
    json_out: bool = False,
    registry_path: Path | None = None,
    max_cost_premium: float | None = None,
    gpu_util: float | None = None,
    live_pricing: bool = False,
    static_pricing: bool = False,
    use_spot: bool | None = None,
    default_spot: bool = False,
) -> None:
    """Shared implementation for ``advise`` and ``train``."""
    job = load_job_spec(yaml_path, gpu_util=gpu_util)
    reg = load_registry(resolve_registry_file(registry_path))

    config = load_config(live_pricing=live_pricing, static_pricing=static_pricing)
    uses_hosted_rankings(config)  # exits now, before any AWS call, without a login or key
    explicit_premium = premium_is_explicit(config, max_cost_premium)
    max_cost_premium, use_spot = resolve_preferences(
        config, max_cost_premium, use_spot, default_spot=default_spot,
    )
    job = resolve_job_data(job, yaml.safe_load(yaml_path.read_text()) or {}, config)

    ranking, _ = build_ranking_service(
        config, reg, prices=load_prices(config, job, reg, use_spot=use_spot),
    )

    request = RankingRequest(max_cost_premium=max_cost_premium, explicit_premium=explicit_premium)
    result = rank_or_exit(ranking, job, request, use_spot=use_spot)
    if not result.regions:
        typer.echo("No regions returned (check the registry).", err=True)
        raise typer.Exit(1)

    if json_out:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
        return

    min_cost = print_ranking(
        result, job, max_cost_premium, use_spot=use_spot and not explicit_premium,
        premium_hint="" if use_spot and not explicit_premium else " Use --max-cost-premium to widen.",
    )
    if explain:
        premium_pct = int(max_cost_premium * 100)
        ceiling = (
            "not applied" if min_cost is None
            else "below the on-demand cost in the normal region"
            + (f", and +{premium_pct}% above the cheapest" if explicit_premium else "") if use_spot
            else f"${request.cost_ceiling_usd(min_cost):.2f} (+{premium_pct}% above cheapest)"
        )
        typer.echo(
            f"  Green rank: IT operational CO2 (live WattTime data; facility overhead excluded). "
            f"Cost ceiling: {ceiling}."
        )


def advise(
    yaml_path: Path = typer.Option(
        ..., "--yaml", "-y", exists=True, dir_okay=False, help="Path to SkyPilot-style job YAML",
    ),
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
        "--gpu-util", min=0.0, max=1.0,
        help="Observed GPU utilization in [0, 1] for the power model.",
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
        live_pricing=live_pricing,
        static_pricing=static_pricing,
        use_spot=spot,
    )


if __name__ == "__main__":
    typer.run(advise)
