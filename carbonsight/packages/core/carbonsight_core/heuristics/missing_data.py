"""Never rank a region that has no carbon data."""

from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.models import EstimateResult, ExcludedRegion


class NoCarbonDataError(Exception):
    """Regions were eligible, but none has carbon data."""


class MissingDataPolicy:
    def apply(
        self, rows: list[EstimateResult], request: RankingRequest
    ) -> tuple[list[EstimateResult], list[ExcludedRegion]]:
        kept: list[EstimateResult] = []
        excluded: list[ExcludedRegion] = []
        for row in rows:
            # A pinned region is the user's choice, but a budget cannot be checked without data.
            pinned = row.cloud_region == request.region_pin and request.carbon_budget_kg is None
            if row.carbon_available or pinned:
                kept.append(row)
            else:
                excluded.append(ExcludedRegion(
                    region=row.cloud_region,
                    rule="missing_data",
                    reason=row.carbon_missing_reason or "no carbon data",
                ))
        if rows and not kept:
            raise NoCarbonDataError(
                f"No carbon data for {len(excluded)} region(s): {excluded[0].reason}"
            )
        return kept, excluded
