"""Shared interface for the rules the ranking service applies in order."""

from dataclasses import dataclass
from typing import Protocol

from carbonsight_core.models import EstimateResult, ExcludedRegion


@dataclass(frozen=True, slots=True)
class RankingRequest:
    max_cost_premium: float = 0.20
    region_pin: str | None = None
    carbon_budget_kg: float | None = None
    regions: frozenset[str] | None = None
    """Rank only these region codes; ``None`` means every region."""
    explicit_premium: bool = False
    """The user chose ``max_cost_premium``, so it limits Spot too."""
    normal_region: str | None = None
    """Where the job would run anyway; ``None`` lets the ranking service work it out."""
    use_spot: bool = False
    on_demand_usd: float | None = None
    """On-demand cost in the normal region. The ranking service sets this and ``use_spot``."""
    unpriced_moves: frozenset[str] = frozenset()
    """Regions where the cost of moving the data there is unknown; set by the ranking service."""

    def cost_ceiling_usd(self, cheapest_usd: float) -> float:
        return cheapest_usd * (1 + self.max_cost_premium)


class RegionPolicy(Protocol):
    def apply(
        self, rows: list[EstimateResult], request: RankingRequest
    ) -> tuple[list[EstimateResult], list[ExcludedRegion]]: ...
