"""GET /v1/ready -> whether the server can answer a ranking request."""

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


@router.get("/ready")
def get_ready(request: Request) -> dict:
    """Ready while at least one grid has a current forecast."""
    status = request.app.state.data.snapshot.status()
    oldest = status.oldest_issued.isoformat(timespec="seconds") if status.oldest_issued else None
    if not status.current:
        since = f"oldest issued {oldest}" if oldest else "none fetched"
        raise HTTPException(
            status_code=503, detail=f"No current forecasts: 0 of {status.total} grids ({since}).",
        )
    return {
        "status": "ready", "grids_current": status.current, "grids_total": status.total,
        "oldest_issued": oldest,
    }
