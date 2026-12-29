"""Drop regions that cost too much more than the cheapest one."""

from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.models import EstimateResult, ExcludedRegion


def excluded_for_cost(
    rows: list[EstimateResult], kept: list[EstimateResult], why: str,
) -> list[ExcludedRegion]:
    """The rows not in ``kept``; ``why`` finishes the sentence "cost $N ..."."""
    return [
        ExcludedRegion(
            region=r.cloud_region, rule="cost_ceiling", reason=f"cost ${r.expected_cost_usd:.2f} {why}",
        )
        for r in rows if r not in kept
    ]


class CostCeilingPolicy:
    def apply(
        self, rows: list[EstimateResult], request: RankingRequest
    ) -> tuple[list[EstimateResult], list[ExcludedRegion]]:
        """Keep rows with cost <= (1 + premium) * cheapest.

        If none qualify, keep the greenest row so output is never empty for non-empty input.
        The ceiling cannot apply when a cost is unknown.
        """
        if not rows:
            return [], []
        costs = [r.expected_cost_usd for r in rows]
        if None in costs:
            return rows, []
        ceiling = request.cost_ceiling_usd(min(costs))
        kept = [r for r in rows if r.expected_cost_usd <= ceiling] or [
            min(rows, key=lambda r: r.expected_co2_kg_mean)
        ]
        return kept, excluded_for_cost(rows, kept, f"is above the ${ceiling:.2f} ceiling")
