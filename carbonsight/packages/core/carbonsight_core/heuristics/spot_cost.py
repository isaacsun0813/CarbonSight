"""Spot has to cost less than running on-demand where the job would normally run."""

from carbonsight_core.heuristics.base import RankingRequest, RegionPolicy
from carbonsight_core.heuristics.cost_ceiling import CostCeilingPolicy, excluded_for_cost
from carbonsight_core.models import EstimateResult, ExcludedRegion

FALLBACK_NOTE = "cost rule:the on-demand cost in the normal region is unknown, so the premium over the cheapest applies"


class SpotBelowOnDemandPolicy:
    """For Spot rankings; on-demand rankings, and ones with nothing to compare, keep ``ceiling``."""

    def __init__(self, ceiling: RegionPolicy = CostCeilingPolicy()) -> None:
        self._ceiling = ceiling

    def apply(
        self, rows: list[EstimateResult], request: RankingRequest
    ) -> tuple[list[EstimateResult], list[ExcludedRegion]]:
        limit = request.on_demand_usd
        if not request.use_spot or any(r.expected_cost_usd is None for r in rows):
            return self._ceiling.apply(rows, request)
        if limit is None:
            kept, excluded = self._ceiling.apply(rows, request)
            return [r.model_copy(update={"notes": [*r.notes, FALLBACK_NOTE]}) for r in kept], excluded
        priced = [r for r in rows if r.cloud_region not in request.unpriced_moves]
        cheaper = [r for r in priced if r.expected_cost_usd < limit]
        excluded = excluded_for_cost(
            priced, cheaper, f"is not below the ${limit:.2f} on-demand cost in the normal region",
        ) + excluded_for_cost(rows, priced, "leaves out moving the data, which cannot be priced")
        # A premium the user chose is a second limit; the built-in one is not.
        if request.explicit_premium:
            cheaper, over = self._ceiling.apply(cheaper, request)
            excluded += over
        return cheaper, excluded
