"""Shared YAML/resolve/setup helpers for CLI job commands.

Command-agnostic helpers used by ``advise``, ``plan-static``, and ``run``:
parsing SkyPilot YAML into a ``JobSpec``, resolving ``carbonsight`` block
fields (CLI wins over YAML), and loading the job, registry, and config.
No Typer commands are defined here. Apart from ``rank_or_exit``'s error and
skip lines, callers keep their credential policy and output format.
"""

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import typer
import yaml
from carbonsight_core.cloud.aws.gpu_catalog import (
    aws_accelerators_for_instance,
    require_aws_shape,
)
from carbonsight_core.cloud.aws.live_prices import resolve_prices
from carbonsight_core.cloud.aws.prices import PriceTable
from carbonsight_core.cloud.aws.s3_data import S3DataReader
from carbonsight_core.cloud.aws.transfer_prices import packaged_transfer_prices
from carbonsight_core.config import Config, ConfigError
from carbonsight_core.estimator.power_model import gpu_power_limit_w
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.heuristics.data_transfer import AssumedNetwork
from carbonsight_core.heuristics.missing_data import NoCarbonDataError
from carbonsight_core.hosted import HostedApi, HostedError, HostedRankingService, NoForecasts
from carbonsight_core.job_data import s3_paths
from carbonsight_core.mapping.registry import DEFAULT_REGISTRY_PATH, Registry
from carbonsight_core.models import (
    DataSource,
    ExcludedRegion,
    ForecastWindow,
    JobSpec,
    RegionRanking,
)
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.watttime import WattTimeAuthError, WattTimeClient


def parse_sky_accelerators(acc: Any) -> tuple[str, int | float]:
    if isinstance(acc, dict) and len(acc) == 1:
        gpu_type, count = next(iter(acc.items()))
    elif isinstance(acc, str) and (match := re.fullmatch(r"\s*(\d+)\s*[xX]\s*([^:\s]+)\s*", acc)):
        count, gpu_type = match.groups()
    elif isinstance(acc, str):
        gpu_type, sep, count = acc.partition(":")
        count = count.strip() if sep else 1
    else:
        raise ValueError("Specify one GPU type and a positive accelerator count.")
    error = "Specify one GPU type and a positive accelerator count."
    if not isinstance(gpu_type, str) or not re.fullmatch(r"[^:\s]+", gpu_type.strip()):
        raise ValueError(error)
    try:
        quantity = Decimal(str(count))
    except InvalidOperation as err:
        raise ValueError(error) from err
    if not quantity.is_finite() or quantity <= 0:
        raise ValueError(error)
    return gpu_type.strip(), int(quantity) if quantity == quantity.to_integral_value() else float(quantity)


_DURATION_PATTERN = re.compile(
    "".join(rf"(?:\s*(\d*\.?\d+)\s*{unit})?" for unit in "dhms"), re.IGNORECASE,
)
_HOURS_PER_UNIT = (24.0, 1.0, 1 / 60, 1 / 3600)


def parse_duration_hours(raw: Any) -> float:
    """'1h30m', '1d', '45s' → hours."""
    match = _DURATION_PATTERN.fullmatch(str(raw).strip())
    if match is None or not any(match.groups()):
        raise ValueError(f"Invalid duration '{raw}': use d, h, m and s, for example 1h30m.")
    return sum(float(part) * hours for part, hours in zip(match.groups(), _HOURS_PER_UNIT) if part)


def parse_finish_by(raw: Any) -> datetime:
    """Parse ISO-8601 finish-by timestamp; ensure timezone-aware UTC."""
    if isinstance(raw, datetime):
        dt = raw
    else:
        dt = datetime.fromisoformat(str(raw).strip())
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def finish_by_from_yaml(
    path: Path,
    *,
    carbonsight_block: dict | None = None,
) -> datetime | None:
    """Read optional ``carbonsight.finish_by`` from a SkyPilot YAML file."""
    cs = carbonsight_block if carbonsight_block is not None else carbonsight_block_from_yaml(path)
    if cs.get("finish_by") is None:
        return None
    return parse_finish_by(cs["finish_by"])


def carbonsight_block_from_yaml(path: Path) -> dict:
    """Return the ``carbonsight`` mapping from a task YAML, or ``{}``."""
    data: dict = yaml.safe_load(path.read_text()) or {}
    return carbonsight_block_from_task(data)


def carbonsight_block_from_task(task: dict) -> dict:
    block = task.get("carbonsight")
    return block if isinstance(block, dict) else {}


def resolve_finish_by(
    cli_finish_by: datetime | None,
    yaml_path: Path,
    *,
    carbonsight_block: dict | None = None,
) -> datetime | None:
    """Deadline for dynamic planning: explicit CLI wins; else YAML ``carbonsight.finish_by``."""
    if cli_finish_by is not None:
        return cli_finish_by
    return finish_by_from_yaml(yaml_path, carbonsight_block=carbonsight_block)


def resolve_carbon_budget_kg(
    cli_carbon_budget_kg: float | None,
    yaml_path: Path,
    *,
    carbonsight_block: dict | None = None,
) -> float | None:
    """Carbon budget: explicit CLI wins; else optional YAML ``carbonsight.carbon_budget_kg``."""
    if cli_carbon_budget_kg is not None:
        return cli_carbon_budget_kg
    cs = (
        carbonsight_block
        if carbonsight_block is not None
        else carbonsight_block_from_yaml(yaml_path)
    )
    raw = cs.get("carbon_budget_kg")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def resolve_carbon_price(
    cli_carbon_price: float | None,
    yaml_path: Path,
    *,
    carbonsight_block: dict | None = None,
) -> float:
    """Shadow carbon price: explicit CLI wins; else YAML ``carbonsight.carbon_price``; else 0."""
    if cli_carbon_price is not None:
        return cli_carbon_price
    cs = (
        carbonsight_block
        if carbonsight_block is not None
        else carbonsight_block_from_yaml(yaml_path)
    )
    raw = cs.get("carbon_price")
    if raw is None:
        return 0.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


CARBONSIGHT_ONLY_YAML_TOP_LEVEL_KEYS = ("carbonsight", "duration")


def strip_carbonsight_only_yaml_keys(data: dict) -> dict:
    """Remove CarbonSight planning keys before handing YAML to SkyPilot."""
    cleaned = dict(data)
    for key in CARBONSIGHT_ONLY_YAML_TOP_LEVEL_KEYS:
        cleaned.pop(key, None)
    return cleaned


def job_spec_from_sky_yaml(path: Path, *, task: dict | None = None) -> JobSpec:
    """SkyPilot-style YAML → JobSpec.

    GPU utilization for the power model is set via CLI ``--gpu-util``.
    """
    data = task if task is not None else (yaml.safe_load(path.read_text()) or {})
    resources = data.get("resources") or {}
    accelerators = resources.get("accelerators")
    instance_type = resources.get("instance_type")
    pinned = aws_accelerators_for_instance(instance_type)
    if accelerators in (None, ""):
        gpu_type, gpu_count = pinned or ("CPU", 0)
    else:
        gpu_type, gpu_count = parse_sky_accelerators(accelerators)
        if pinned and (gpu_type.upper(), gpu_count) != pinned:
            raise ValueError(
                f"{instance_type} requires {pinned[0]}:{pinned[1]}; "
                f"requested {gpu_type}:{gpu_count}."
            )
    constraints = {
        key: value for key, value in resources.items()
        if key not in {
            "accelerators", "instance_type", "cpus", "memory", "cloud", "region", "zone", "infra", "use_spot", "disk_size",
        } and value is not None
    }
    shapes = {}
    for key in ("cpus", "memory"):
        value = resources.get(key)
        if isinstance(value, str) and value.endswith("+"):
            constraints[key] = value
            value = value[:-1]
        shapes[key] = value
    duration = data.get("duration")
    duration_hours = None if duration is None else parse_duration_hours(duration)
    if duration_hours == 0:
        raise ValueError(f"Invalid duration '{duration}': a job's duration must be greater than zero.")
    return JobSpec(
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        **({"duration_hours": duration_hours} if duration_hours is not None else {}),
        gpu_power_limit_w=carbonsight_block_from_task(data).get("gpu_power_limit_w"),
        cpu_count=shapes["cpus"],
        mem_gib=shapes["memory"],
        num_nodes=data.get("num_nodes", 1),
        instance_type=instance_type,
        constraints=constraints,
    )


def resolve_live_aws_pricing(
    config: Config,
    *,
    live_pricing: bool,
    static_pricing: bool,
) -> bool:
    """CLI/env precedence: --static-pricing > --live-pricing > CARBONSIGHT_LIVE_AWS_PRICING."""
    if static_pricing and live_pricing:
        typer.echo("Error: use only one of --live-pricing and --static-pricing.", err=True)
        raise typer.Exit(1)
    if static_pricing:
        return False
    if live_pricing:
        return True
    return bool(config.live_aws_pricing)


def load_job_spec(
    yaml_path: Path, *, gpu_util: float | None, task: dict | None = None,
) -> JobSpec:
    """Load the ``JobSpec`` and apply ``--gpu-util``."""
    try:
        job = job_spec_from_sky_yaml(yaml_path, task=task)
        require_aws_shape(job)
        gpu_power_limit_w(job)
    except ValueError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(1) from err
    if gpu_util is not None:
        job = job.model_copy(update={"gpu_utilization": gpu_util})
    if not job.has_duration_estimate:
        typer.echo(
            "Runtime unknown: carbon and cost estimates compare one hour of execution, "
            "not the whole job. Completion is determined by SkyPilot job status.",
            err=True,
        )
    return job


_SET_DATA = "set carbonsight.data (region and size_gb) in the job file"


def resolve_job_data(
    job: JobSpec, task: dict, config: Config, extra_paths: Sequence[str] = (),
) -> JobSpec:
    """``job`` with where its data is, from ``carbonsight.data`` or the task's S3 paths.

    Prints what was found, and what could not be counted, to stderr.
    """
    override = carbonsight_block_from_task(task).get("data")
    if override is None:
        sources, found = _detect_data(s3_paths(task, extra_paths), config)
    else:
        sources, found = _declared_data(override)
    job = job.model_copy(update={"data": tuple(sources)})
    if found:
        typer.echo(
            f"Data: {', '.join(found)}. Costs, CO2 and times include moving it once, "
            f"{AssumedNetwork().label}.",
            err=True,
        )
        if not job.has_duration_estimate:
            typer.echo("Set duration to spread the cost of moving over the whole job.", err=True)
    return job


def _data_text(gb: float, region: str, origin: str) -> str:
    # Rounding to two decimals would print a tiny dataset as 0 GB.
    size = f"{gb:.2g}" if 0 < gb < 1 else f"{round(gb, 2):,g}"
    return f"{size} GB in {region} ({origin})"


def _declared_data(raw: Any) -> tuple[list[DataSource], list[str]]:
    try:
        if set(raw) != {"region", "size_gb"}:
            raise ValueError
        source = DataSource(region=raw["region"], size_gb=float(raw["size_gb"]))
    except (TypeError, ValueError):
        typer.echo("Error: carbonsight.data needs a region and a size_gb of 0 or more.", err=True)
        raise typer.Exit(1) from None
    if source.region not in packaged_transfer_prices().usd_per_gb:
        typer.echo(f"Error: carbonsight.data: unknown AWS region {source.region!r}.", err=True)
        raise typer.Exit(1)
    return [source], [_data_text(source.size_gb, source.region, "carbonsight.data")]


def _detect_data(paths: list[str], config: Config) -> tuple[list[DataSource], list[str]]:
    if not paths:
        typer.echo(
            "Data transfer is not included: no s3:// path found in the job file. "
            "If your script loads data itself, set carbonsight.data.",
            err=True,
        )
        return [], []
    reader = S3DataReader(config)
    sources: list[DataSource] = []
    found: list[str] = []
    for path in paths:
        bucket, _, prefix = path.removeprefix("s3://").partition("/")
        region = reader.bucket_region(bucket)
        if region is None:
            typer.echo(
                f"Could not find the region of {path}, so moving it is not included; {_SET_DATA}.",
                err=True,
            )
            continue
        size = reader.size_gb(bucket, prefix, region)
        sources.append(DataSource(region=region, size_gb=None if size is None else size.gb))
        if region not in packaged_transfer_prices().usd_per_gb:
            typer.echo(
                f"No transfer price from {region}, so moving {path} is not included.", err=True,
            )
        elif size is None:
            typer.echo(
                f"The size of {path} in {region} is unknown, so moving it is not included; {_SET_DATA}.",
                err=True,
            )
        else:
            text = _data_text(size.gb, region, path)
            found.append(f"at least {text}" if size.partial else text)
    return sources, found


def resolve_registry_file(registry_path: Path | None) -> Path:
    """``registry_path``, else the packaged registry; exit 1 if it does not exist."""
    path = registry_path or DEFAULT_REGISTRY_PATH
    if not path.exists():
        typer.echo(f"Error: registry file not found: {path}", err=True)
        raise typer.Exit(1)
    return path


def load_registry(registry_file: Path) -> Registry:
    """Load the mapping registry from ``registry_file``."""
    registry = Registry()
    registry.load_json(registry_file)
    return registry


def load_config(*, live_pricing: bool, static_pricing: bool) -> Config:
    """Load env config and apply the live/static pricing flags. No credential check."""
    try:
        config = Config.from_env()
    except ConfigError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(1) from None
    config.live_aws_pricing = resolve_live_aws_pricing(
        config, live_pricing=live_pricing, static_pricing=static_pricing
    )
    return config


def require_watttime_login(config: Config) -> None:
    if not config.has_watttime_login:
        typer.echo("Error: WattTime login is missing (WATTTIME_USERNAME, WATTTIME_PASSWORD). Run: carbonsight setup", err=True)
        raise typer.Exit(1)


def uses_hosted_rankings(config: Config) -> bool:
    """False with a WattTime login, True with a service key and URL; exit 1 with neither."""
    if config.has_watttime_login:
        return False
    if config.api_key and config.api_url:
        return True
    typer.echo(
        "Error: no way to get carbon data. Set a WattTime login (WATTTIME_USERNAME, WATTTIME_PASSWORD) "
        "or a service key (CARBONSIGHT_API_KEY, CARBONSIGHT_API_URL). Run: carbonsight setup",
        err=True,
    )
    raise typer.Exit(1)


def build_ranking_service(
    config: Config, registry: Registry, **checkers: Any,
) -> tuple[AwsRegionRankingService, WattTimeClient | NoForecasts]:
    """The ranking service and its forecast source, for whichever login is set."""
    if not uses_hosted_rankings(config):
        watt_time = WattTimeClient(config)
        return AwsRegionRankingService(registry, watt_time, **checkers), watt_time
    try:
        api = HostedApi(config.api_url, config.api_key)
    except HostedError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(1) from None
    return HostedRankingService(registry, api, **checkers), NoForecasts()


def resolve_preferences(
    config: Config, max_cost_premium: float | None, use_spot: bool | None, *, default_spot: bool | None,
) -> tuple[float, bool | None]:
    """Flag, else saved preference, else the command's default; say when a saved one changes a default.

    ``default_spot=None`` is for a command with no Spot choice.
    """
    saved = []
    if max_cost_premium is None:
        max_cost_premium = config.max_cost_premium
        if max_cost_premium != RankingRequest().max_cost_premium:
            saved.append(f"up to {max_cost_premium * 100:g}% extra cost")
    if use_spot is None and default_spot is not None:
        use_spot = default_spot if config.use_spot is None else config.use_spot
        if use_spot != default_spot:
            saved.append("Spot" if use_spot else "on-demand")
    if saved:
        typer.echo(f"Using your saved preference: {', '.join(saved)}.", err=True)
    return max_cost_premium, use_spot


def premium_is_explicit(config: Config, flag: float | None) -> bool:
    """Whether the user chose the cost premium, rather than leaving the built-in one."""
    return flag is not None or config.max_cost_premium_set


def load_prices(
    config: Config, job: JobSpec, registry: Registry, *, use_spot: bool,
) -> PriceTable:
    """The prices for one command; warns when live AWS pricing falls back."""
    # The baseline may pick a region without a grid mapping, so every AWS region needs a price.
    regions = [entry.region_code for entry in registry.all_regions() if entry.provider == "aws"]
    prices, warning = resolve_prices(config, job, regions, use_spot=use_spot)
    if warning:
        typer.echo(f"Warning: {warning}", err=True)
    return prices


def _echo_skipped(excluded: list[ExcludedRegion]) -> None:
    for skipped in excluded:
        if skipped.rule != "cost_ceiling":
            typer.echo(f"  Skipping {skipped.region}: {skipped.reason}", err=True)


def rank_or_exit(
    service: AwsRegionRankingService, job: JobSpec, request: RankingRequest, *, use_spot: bool,
    suggest_no_spot: bool = True,
) -> RegionRanking:
    """Rank regions, printing skips to stderr; exit 1 on a rejected login, no carbon data or a service error."""
    try:
        ranking = service.rank(job, request, use_spot=use_spot)
    except (WattTimeAuthError, NoCarbonDataError, HostedError) as err:
        _echo_skipped(getattr(err, "excluded", []))
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(1) from err
    reason = next((r.cost_missing_reason for r in ranking.regions if r.cost_missing_reason), None)
    if reason:
        typer.echo(f"Cost unknown: {reason}. The cost ceiling was not applied.", err=True)
    if any(r.transfer_hours is not None and r.transfer_co2_kg is None for r in ranking.regions):
        typer.echo(
            "CO2 of moving the data is unknown (no forecast where it is), so CO2 values leave it out.",
            err=True,
        )
    _echo_skipped(ranking.excluded)
    if not ranking.regions and suggest_no_spot:
        for skipped in ranking.excluded:
            if skipped.rule == "cost_ceiling":
                typer.echo(f"  Skipping {skipped.region}: {skipped.reason}. --no-spot runs on-demand.", err=True)
    for note in sorted({n for row in ranking.regions for n in row.notes if n.startswith("cost rule:")}):
        typer.echo(f"Warning: {note.removeprefix('cost rule:')}.", err=True)
    return ranking


def forecast_window_line(window: ForecastWindow) -> str:
    line = f"Forecast window: {window.start_utc:%Y-%m-%d %H:%M} to {window.end_utc:%Y-%m-%d %H:%M} UTC"
    if window.extrapolated_hours:
        line += f" (last {window.extrapolated_hours:g}h extrapolated from the forecast's final 24h)"
    return line
