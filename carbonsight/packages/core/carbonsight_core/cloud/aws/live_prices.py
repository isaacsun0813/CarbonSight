"""This account's current prices, falling back to the packaged price list."""

from collections.abc import Sequence
from datetime import UTC, datetime

from carbonsight_core.cloud.aws.enabled_regions import EnabledRegionsProvider
from carbonsight_core.cloud.aws.gpu_catalog import GPU_PRICE_FILE, aws_instance_for_job
from carbonsight_core.cloud.aws.ondemand_pricing import OnDemandPriceProvider
from carbonsight_core.cloud.aws.prices import LIVE_SOURCE, PriceTable, packaged_prices
from carbonsight_core.cloud.aws.spot_pricing import SpotPriceProvider
from carbonsight_core.config import Config
from carbonsight_core.models import JobSpec


def resolve_prices(
    config: Config,
    job: JobSpec,
    regions: Sequence[str],
    *,
    use_spot: bool,
    on_demand_provider: OnDemandPriceProvider | None = None,
    spot_provider: SpotPriceProvider | None = None,
    enabled_regions_provider: EnabledRegionsProvider | None = None,
) -> tuple[PriceTable, str | None]:
    """:func:`load_live_prices` for the one instance type a job runs on."""
    spec = aws_instance_for_job(job)
    if spec is None:
        return packaged_prices(), None
    return load_live_prices(
        config,
        [spec.instance_type],
        regions,
        use_spot=use_spot,
        on_demand_provider=on_demand_provider,
        spot_provider=spot_provider,
        enabled_regions_provider=enabled_regions_provider,
    )


def load_all_prices(config: Config, regions: Sequence[str]) -> tuple[PriceTable, str | None]:
    """:func:`load_live_prices` for every instance type that can be ranked, Spot included."""
    return load_live_prices(config, list(GPU_PRICE_FILE["instances"]), regions, use_spot=True)


def load_live_prices(
    config: Config,
    instance_types: Sequence[str],
    regions: Sequence[str],
    *,
    use_spot: bool,
    on_demand_provider: OnDemandPriceProvider | None = None,
    spot_provider: SpotPriceProvider | None = None,
    enabled_regions_provider: EnabledRegionsProvider | None = None,
) -> tuple[PriceTable, str | None]:
    """
    Return ``(prices, warning)``.

    Live and packaged prices are never mixed, so that regions stay comparable: any AWS error
    falls back to the packaged list for every region. Without boto3 or credentials the fallback
    is silent. A region AWS quotes no price for is left out of the live table.
    """
    packaged = packaged_prices()
    if not config.live_aws_pricing:
        return packaged, None
    on_demand_provider = on_demand_provider or OnDemandPriceProvider(config)
    try:
        if not on_demand_provider.has_credentials():
            return packaged, None
        enabled = (enabled_regions_provider or EnabledRegionsProvider(config)).enabled_region_codes()
        on_demand = {}
        for instance in instance_types:
            quotes = on_demand_provider.on_demand_prices(instance)
            on_demand.update({
                (instance, region): quotes[region]
                for region in regions
                if region in quotes and (enabled is None or region in enabled)
            })
        spot = None
        if use_spot:
            spot_provider = spot_provider or SpotPriceProvider(config)
            spot = {
                (instance, region): price for instance, region in on_demand
                if (price := spot_provider.spot_price(instance, region)) is not None
            }
    except Exception as err:  # noqa: BLE001 - pricing must never stop a command
        return packaged, _fallback_warning(packaged, f"live AWS pricing failed ({err})")
    if not (spot if use_spot else on_demand):
        names = ", ".join(instance_types)
        return packaged, _fallback_warning(packaged, f"AWS quoted no live price for {names}")
    return PriceTable(source=LIVE_SOURCE, as_of=datetime.now(UTC), on_demand=on_demand, spot=spot), None


def _fallback_warning(packaged: PriceTable, problem: str) -> str:
    return f"{problem}; using the {packaged.label(use_spot=False)}."
