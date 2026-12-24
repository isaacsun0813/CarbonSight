"""GET /v1/regions -> cloud regions + mapping confidence."""

from carbonsight_core.mapping.registry import Registry
from fastapi import APIRouter, Depends

from carbonsight_api.deps import get_registry

router = APIRouter()


@router.get("/regions")
def get_regions(reg: Registry = Depends(get_registry)) -> list[dict]:
    """Return cloud regions with mapping confidence."""
    out = []
    for entry in reg.all_regions():
        out.append({
            "provider": entry.provider,
            "region_code": entry.region_code,
            "display_name": entry.display_name,
            "country": entry.country,
            "confidence": entry.confidence,
            "label": entry.confidence_label,
            "wt_regions": [{"wt_region": r, "weight": w} for r, w in entry.wt_regions],
        })
    return out
