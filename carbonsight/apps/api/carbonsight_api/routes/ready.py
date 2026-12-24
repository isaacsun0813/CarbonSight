"""GET /v1/ready -> whether the server can answer a ranking request."""

from fastapi import APIRouter

from carbonsight_api.deps import require_watttime_config

router = APIRouter()


@router.get("/ready")
def get_ready() -> dict:
    """Reads the configuration only: a WattTime call here would let callers spend quota."""
    require_watttime_config()
    return {"status": "ready"}
