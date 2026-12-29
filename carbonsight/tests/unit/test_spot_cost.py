"""Spot must cost less than on-demand in the normal region."""

from datetime import UTC, datetime, timedelta

import pytest
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.heuristics.normal_region import NormalRegionRule
from carbonsight_core.heuristics.spot_cost import FALLBACK_NOTE, SpotBelowOnDemandPolicy
from carbonsight_core.models import EstimateResult

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _row(region: str, cost: float) -> EstimateResult:
    return EstimateResult(
        cloud="aws", cloud_region=region, expected_co2_kg_mean=1.0, expected_co2_kg_p10=1.0,
        expected_co2_kg_p90=1.0, expected_cost_usd=cost, mapping_confidence=1.0, watttime_regions=[],
        forecast_window_start_utc=T0, forecast_window_end_utc=T0 + timedelta(hours=1),
    )


ROWS = [_row("cheapest", 4.0), _row("dearer", 9.0), _row("full-price", 10.0)]


@pytest.mark.parametrize(("request_", "kept"), [
    # 9 is far over 20% above the cheapest Spot, but still cheaper than on-demand.
    (RankingRequest(use_spot=True, on_demand_usd=10.0), ["cheapest", "dearer"]),
    (RankingRequest(use_spot=True, on_demand_usd=10.0, explicit_premium=True), ["cheapest"]),
    (RankingRequest(use_spot=True), ["cheapest"]),
    (RankingRequest(), ["cheapest"]),
])
def test_spot_cost_limit(request_, kept) -> None:
    rows, excluded = SpotBelowOnDemandPolicy().apply(ROWS, request_)
    assert [r.cloud_region for r in rows] == kept
    assert len(excluded) == len(ROWS) - len(kept)
    assert (FALLBACK_NOTE in rows[0].notes) is (request_.use_spot and request_.on_demand_usd is None)


@pytest.mark.parametrize(("pinned", "data", "cheapest", "expected"), [
    ("eu-west-1", "us-east-1", "us-west-2", ("eu-west-1", "pinned in your job")),
    (None, "us-east-1", "us-west-2", ("us-east-1", "where your data is")),
    (None, None, "us-west-2", ("us-west-2", "cheapest on-demand region")),
    (None, None, None, None),
])
def test_normal_region_order(pinned, data, cheapest, expected) -> None:
    assert NormalRegionRule().choose(pinned, data, lambda: cheapest) == expected
