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

    def cost_ceiling_usd(self, cheapest_usd: float) -> float:
        return cheapest_usd * (1 + self.max_cost_premium)


class RegionPolicy(Protocol):
    def apply(
        self, rows: list[EstimateResult], request: RankingRequest
    ) -> tuple[list[EstimateResult], list[ExcludedRegion]]: ...
