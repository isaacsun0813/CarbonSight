"""Spot prices to assume when AWS has not quoted one."""

from dataclasses import dataclass
from typing import Protocol


class SpotPricePolicy(Protocol):
    @property
    def label(self) -> str: ...

    def spot_usd(self, on_demand_usd: float) -> float: ...


@dataclass(frozen=True, slots=True)
class FixedFractionSpotPrice:
    """A flat guess; real Spot prices differ by region, zone and hour."""

    fraction: float = 0.35

    @property
    def label(self) -> str:
        return f"spot estimated at {self.fraction:.0%} of on-demand"

    def spot_usd(self, on_demand_usd: float) -> float:
        return on_demand_usd * self.fraction
