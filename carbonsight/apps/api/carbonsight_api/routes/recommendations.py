"""POST /v1/recommendations -> ranked list (same rules as CLI advise)."""

from carbonsight_core.cloud.aws.gpu_catalog import require_aws_shape
from carbonsight_core.estimator.power_model import gpu_power_limit_w
from carbonsight_core.heuristics.base import RankingRequest
from carbonsight_core.heuristics.missing_data import NoCarbonDataError
from carbonsight_core.mapping.registry import Registry
from carbonsight_core.models import JobSpec
from carbonsight_core.region_ranking import AwsRegionRankingService
from carbonsight_core.watttime import WattTimeAuthError, WattTimeClient
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from carbonsight_api.deps import get_registry, require_watttime_config

router = APIRouter()


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Error messages repeat this value, so it must not be able to break their one line.
    gpu_type: str = Field("T4", max_length=40, pattern=r"^[\w .-]+$")
    gpu_count: int = Field(1, gt=0, le=64)
    duration_hours: float = Field(1.0, gt=0, le=720)
    gpu_power_limit_w: float | None = Field(None, gt=0, le=2000)
    cpu_count: int | None = Field(None, ge=1, le=1024)
    mem_gib: float | None = Field(None, gt=0, le=32768)
    gpu_utilization: float | None = Field(
        None, ge=0, le=1,
        description="Optional GPU utilization in [0, 1] to fix the power model (same as CLI --gpu-util).",
    )
    max_cost_premium: float = Field(
        0.20, ge=0, le=10,
        description="Max fractional cost above cheapest region (0.2 = 20%%); same as CLI --max-cost-premium.",
    )


@router.post("/recommendations")
def post_recommendations(
    req: RecommendationRequest, reg: Registry = Depends(get_registry),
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
    )
    try:
        require_aws_shape(job)
        gpu_power_limit_w(job)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    watt_time = WattTimeClient(require_watttime_config())
    ranking = AwsRegionRankingService(reg, watt_time)
    try:
        result = ranking.rank(job, RankingRequest(max_cost_premium=req.max_cost_premium))
    except (WattTimeAuthError, NoCarbonDataError) as err:
        raise HTTPException(status_code=503, detail=str(err)) from err
    if not result.regions:
        raise HTTPException(status_code=503, detail="No region can be ranked for this job.")
    return result.model_dump(mode="json")
