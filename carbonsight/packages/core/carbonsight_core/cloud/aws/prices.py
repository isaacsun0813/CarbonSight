"""The one set of prices a command ranks, plans and totals with."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import cache

from carbonsight_core.cloud.aws.gpu_catalog import GPU_PRICE_FILE, aws_instance_for_job
from carbonsight_core.heuristics.spot_price import FixedFractionSpotPrice, SpotPricePolicy
from carbonsight_core.models import JobSpec

PUBLIC_PRICE_LIST = "AWS public price list"
LIVE_SOURCE = "AWS live"


@dataclass(frozen=True, slots=True)
class PriceTable:
    """USD per instance-hour, keyed by (instance_type, region)."""

    source: str
    as_of: datetime
    on_demand: Mapping[tuple[str, str], float]
    spot: Mapping[tuple[str, str], float] | None = None
    spot_policy: SpotPricePolicy = FixedFractionSpotPrice()

    def hourly_usd(self, job: JobSpec, region: str, *, use_spot: bool) -> float | None:
        """USD per hour for all the job's nodes, or None if the region has no price."""
        if not job.gpu_count:
            return 0.0
        spec = aws_instance_for_job(job)
        if spec is None:
            return None
        key = (spec.instance_type, region)
        if use_spot and self.spot is not None:
            price = self.spot.get(key)
        else:
            price = self.on_demand.get(key)
            if use_spot and price is not None:
                price = self.spot_policy.spot_usd(price)
        return None if price is None else price * job.num_nodes

    def regions_for(self, job: JobSpec) -> frozenset[str]:
        spec = aws_instance_for_job(job)
        return frozenset(
            region for instance_type, region in self.on_demand
            if not job.gpu_count or (spec is not None and instance_type == spec.instance_type)
        )

    def label(self, *, use_spot: bool) -> str:
        # Live prices move within a day; the public list is only dated.
        dated = "%Y-%m-%d %H:%M UTC" if self.source == LIVE_SOURCE else "%Y-%m-%d"
        label = f"{self.source}, {self.as_of:{dated}}"
        if use_spot and self.spot is None:
            label += f"; {self.spot_policy.label}"
        return label


@cache
def packaged_prices() -> PriceTable:
    return PriceTable(
        source=PUBLIC_PRICE_LIST,
        as_of=datetime.fromisoformat(GPU_PRICE_FILE["as_of"]),
        on_demand={
            (name, region): usd
            for name, row in GPU_PRICE_FILE["instances"].items()
            for region, usd in row["usd_per_hour"].items()
        },
    )
