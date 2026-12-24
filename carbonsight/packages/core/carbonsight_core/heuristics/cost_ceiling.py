"""Greenest first, within a premium over the cheapest region."""

from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.models import EstimateResult, ExcludedRegion


class CostCeilingPolicy:
    def apply(
        self, rows: list[EstimateResult], request: RankingRequest
    ) -> tuple[list[EstimateResult], list[ExcludedRegion]]:
        """Sort by mean CO₂ and keep rows with cost <= (1 + premium) * cheapest.

        If none qualify, keep the greenest row so output is never empty for non-empty input.
        """
        if not rows:
            return [], []
        by_co2 = sorted(rows, key=lambda r: r.expected_co2_kg_mean)
        ceiling = request.cost_ceiling_usd(min(r.expected_cost_usd for r in rows))
        kept = [r for r in by_co2 if r.expected_cost_usd <= ceiling] or by_co2[:1]
        excluded = [
            ExcludedRegion(
                region=r.cloud_region,
                rule="cost_ceiling",
                reason=f"cost ${r.expected_cost_usd:.2f} is above the ${ceiling:.2f} ceiling",
            )
            for r in by_co2 if r not in kept
        ]
        return kept, excluded
