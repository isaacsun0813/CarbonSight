"""POST /v1/recommendations -> ranked list (same rules as CLI advise)."""

from typing import Annotated

from carbonsight_core.cloud.aws.gpu_catalog import require_aws_shape
from carbonsight_core.cloud.aws.prices import packaged_prices
from carbonsight_core.estimator.power_model import gpu_power_limit_w
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.heuristics.missing_data import NoCarbonDataError
from carbonsight_core.mapping.registry import Registry
from carbonsight_core.models import DataSource, EstimateResult, JobSpec
from carbonsight_core.region_ranking import AwsRegionRankingService
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from carbonsight_api.deps import get_registry
from carbonsight_api.refresh import SERVED_FORECAST_HOURS

router = APIRouter()

# Error messages repeat these values, so they must not be able to break their one line.
_Code = Annotated[str, Field(max_length=40, pattern=r"^[\w .-]+$")]


class _Data(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    region: _Code
    size_gb: float | None = Field(None, ge=0, le=1e9, description="Omit when not known.")


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    gpu_type: _Code = "T4"
    gpu_count: int = Field(1, gt=0, le=64)
    duration_hours: float = Field(1.0, ge=1, le=720)
    gpu_power_limit_w: float | None = Field(None, gt=0, le=2000)
    cpu_count: int | None = Field(None, ge=1, le=1024)
    mem_gib: float | None = Field(None, gt=0, le=32768)
    gpu_utilization: float | None = Field(
        None, ge=0, le=1,
        description="Optional GPU utilization in [0, 1] to fix the power model (same as CLI --gpu-util).",
    )
    max_cost_premium: float = Field(
        0.20, ge=0, le=10,
        description="Max fractional cost above cheapest region (0.2 = 20%%); same as CLI --max-cost-premium. "
        "With use_spot it limits only if sent.",
    )
    use_spot: bool = False
    num_nodes: int = Field(1, ge=1, le=1000)
    instance_type: _Code | None = None
    region_pin: _Code | None = None
    carbon_budget_kg: float | None = Field(None, ge=0, le=1e9)
    regions: list[_Code] | None = Field(
        None, max_length=50, description="Rank only these regions, such as those you can launch in.",
    )
    normal_region: _Code | None = Field(
        None, description="Where the job would run anyway. Spot must cost less than on-demand there.",
    )
    data: list[_Data] = Field(
        default_factory=list, max_length=20,
        description="Where the job's data is and how big; moving it is added to each region.",
    )


def _coarse(row: EstimateResult) -> EstimateResult:
    """Carbon to two significant figures, which blurs the forecast value it came from."""
    if row.transfer_co2_kg is not None:
        # With a large size, this value alone would give away the exact rate.
        row = row.model_copy(update={"transfer_co2_kg": float(f"{row.transfer_co2_kg:.2g}")})
    if not row.carbon_available:
        return row
    exact = row.expected_co2_kg_mean
    mean = float(f"{exact:.2g}")

    def spread(value: float) -> float:
        # Scaled from the rounded mean: rounding each value alone would narrow down the exact one.
        return float(f"{mean * value / exact:.2g}") if exact else 0.0

    return row.model_copy(update={
        "expected_co2_kg_mean": mean,
        "expected_co2_kg_p10": spread(row.expected_co2_kg_p10),
        "expected_co2_kg_p90": spread(row.expected_co2_kg_p90),
    })


@router.post("/recommendations")
def post_recommendations(
    req: RecommendationRequest, http: Request, reg: Registry = Depends(get_registry),
) -> dict:
    """Rank regions greenest-first, filtered by cost premium vs cheapest (matches `carbonsight advise`)."""
    job = JobSpec(
        gpu_type=req.gpu_type,
        gpu_count=req.gpu_count,
        **({"duration_hours": req.duration_hours} if "duration_hours" in req.model_fields_set else {}),
        gpu_power_limit_w=req.gpu_power_limit_w,
        cpu_count=req.cpu_count,
        mem_gib=req.mem_gib,
        gpu_utilization=req.gpu_utilization,
        num_nodes=req.num_nodes,
        instance_type=req.instance_type,
        data=tuple(DataSource(region=d.region, size_gb=d.size_gb) for d in req.data),
    )
    try:
        require_aws_shape(job)
        gpu_power_limit_w(job)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    data = http.app.state.data
    prices = data.prices()
    # As the CLI does: a live table can lack an instance altogether, such as one with no Spot quote.
    if all(
        prices.hourly_usd(job, entry.region_code, use_spot=req.use_spot) is None
        for entry in reg.all_regions() if entry.provider == "aws"
    ):
        prices = packaged_prices()
    ranking = AwsRegionRankingService(
        reg, data.snapshot, prices=prices, forecast_hours=SERVED_FORECAST_HOURS,
    )
    try:
        request = RankingRequest(
            max_cost_premium=req.max_cost_premium,
            explicit_premium="max_cost_premium" in req.model_fields_set,
            normal_region=req.normal_region,
            region_pin=req.region_pin,
            carbon_budget_kg=req.carbon_budget_kg,
            regions=None if req.regions is None else frozenset(req.regions),
        )
        result = ranking.rank(job, request, use_spot=req.use_spot)
    except NoCarbonDataError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err
    if not result.regions:
        why = next((f" {s.region}: {s.reason}." for s in result.excluded if s.rule == "cost_ceiling"), "")
        raise HTTPException(status_code=503, detail=f"No region can be ranked for this job.{why}")
    result = result.model_copy(update={"regions": [_coarse(row) for row in result.regions]})
    return result.model_dump(mode="json")
