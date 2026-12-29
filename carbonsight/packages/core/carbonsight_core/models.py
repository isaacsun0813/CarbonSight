"""Core types per CarbonSight Technical Design: JobSpec, EstimateResult."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator


class DataSource(BaseModel):
    """Data the job reads from one region. It holds no bucket name, so none is stored or sent."""

    model_config = ConfigDict(frozen=True)

    region: str
    size_gb: float | None = Field(None, ge=0, allow_inf_nan=False, description="None when not known")


class JobSpec(BaseModel):
    """Specification for an ML job used for carbon and cost estimation."""

    gpu_type: str = Field(..., description="e.g. T4, A100, H100")
    gpu_count: int | float = Field(1, ge=0, allow_inf_nan=False)
    duration_hours: float = Field(1.0, gt=0, allow_inf_nan=False, description="Estimated runtime; omission uses a one-hour comparison")
    gpu_power_limit_w: float | None = Field(
        None, gt=0, allow_inf_nan=False,
        description="Optional maximum board power per GPU in watts; overrides the sourced catalog",
    )
    num_nodes: int = Field(1, gt=0)
    instance_type: str | None = None
    cpu_count: int | None = None
    mem_gib: float | None = None
    data: tuple[DataSource, ...] = ()
    start_time_utc: datetime | None = None  # None => "now"
    constraints: dict[str, Any] = Field(default_factory=dict)
    gpu_utilization: float | None = Field(
        default=None,
        description=(
            "Observed GPU utilization in [0, 1]. "
            "When set, GPU draw uses this value instead of sampling utilization."
        ),
    )

    @property
    def known_data_gb(self) -> dict[str, float]:
        """GB per region, over the sources whose size is known."""
        totals: dict[str, float] = {}
        for source in self.data:
            if source.size_gb is not None:
                totals[source.region] = totals.get(source.region, 0.0) + source.size_gb
        return totals

    @property
    def data_region(self) -> str | None:
        """The region that holds the most data, or None without data."""
        known = self.known_data_gb
        return max(
            (source.region for source in self.data),
            key=lambda region: known.get(region, 0.0),
            default=None,
        )

    @property
    def has_duration_estimate(self) -> bool:
        return "duration_hours" in self.model_fields_set

    def require_duration_estimate(self) -> float:
        if not self.has_duration_estimate:
            raise ValueError("Deadline planning requires an explicit estimated duration (e.g. duration: 2h).")
        return self.duration_hours

    @field_validator("gpu_utilization")
    @classmethod
    def _clamp_gpu_utilization(cls, v: float | None) -> float | None:
        if v is None:
            return None
        return max(0.0, min(1.0, v))


class EstimateResult(BaseModel):
    """IT operational carbon and cost estimate for one region option."""

    cloud: str
    cloud_region: str
    watttime_regions: list[tuple[str, float]] = Field(
        ..., description="(region_code, weight); weights sum to 1.0"
    )
    expected_cost_usd: float | None = None
    cost_missing_reason: str | None = None
    expected_co2_kg_mean: float | None = Field(
        None, description="Mean IT operational CO2 estimate; facility overhead excluded",
    )
    expected_co2_kg_p10: float | None = Field(
        None, description="P10 IT operational CO2 estimate; facility overhead excluded",
    )
    expected_co2_kg_p90: float | None = Field(
        None, description="P90 IT operational CO2 estimate; facility overhead excluded",
    )
    carbon_missing_reason: str | None = None
    transfer_cost_usd: float | None = Field(
        None, description="Moving the data here once; included in expected_cost_usd",
    )
    transfer_co2_kg: float | None = Field(
        None, description="CO2 of that move; included in the expected CO2 values",
    )
    transfer_hours: float | None = Field(None, description="Time the move takes")
    mapping_confidence: float = Field(..., ge=0, le=1)
    notes: list[str] = Field(default_factory=list)

    @computed_field
    @property
    def carbon_available(self) -> bool:
        return self.expected_co2_kg_mean is not None


class ExcludedRegion(BaseModel):
    """A region left out of a ranking, and the rule that left it out."""

    region: str
    rule: Literal["preflight", "missing_data", "cost_ceiling"]
    reason: str


class ForecastWindow(BaseModel):
    """The job window every ranked region was averaged over."""

    start_utc: datetime
    end_utc: datetime
    extrapolated_hours: float = 0.0


class RegionRanking(BaseModel):
    """Ranked regions, greenest first, plus what was left out."""

    regions: list[EstimateResult]
    excluded: list[ExcludedRegion]
    forecast_window: ForecastWindow
    price_source: str | None = Field(
        ..., description="Where the costs came from, and their date; null when cost is unknown",
    )


class ActualRunResult(BaseModel):
    """Post-run IT operational CO₂ estimate, cost, and observed duration."""

    cloud: str
    cloud_region: str
    watttime_regions: list[tuple[str, float]] = Field(
        ..., description="(region_code, weight); weights sum to 1.0"
    )
    actual_start_utc: datetime
    actual_end_utc: datetime
    actual_duration_hours: float
    actual_co2_kg: float | None
    actual_cost_usd: float | None
    estimated_co2_kg: float = Field(..., description="Pre-run estimate (mean) for comparison")
    co2_savings_vs_estimate_pct: float = Field(
        ..., description="(estimated - actual) / estimated * 100; positive = used less than predicted"
    )
