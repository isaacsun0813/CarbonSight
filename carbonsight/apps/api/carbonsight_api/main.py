"""FastAPI app: recommendations, regions, health and readiness."""

from importlib.metadata import version

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from carbonsight_api.routes import ready, recommendations, regions

app = FastAPI(
    title="CarbonSight API (experimental)",
    description="Experimental: it may change. Do not expose it to the internet.",
    version=version("carbonsight"),
)


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, err: RequestValidationError) -> JSONResponse:
    first = err.errors()[0]
    name = first["loc"][-1]
    # The caller chooses unknown field names, so only a short, plain one is repeated.
    plain = isinstance(name, str) and name.isascii() and name.isidentifier() and len(name) <= 40
    field = name if plain else "body"
    return JSONResponse({"detail": f"{field}: {first['msg']}"}, status_code=422)


@app.exception_handler(Exception)
def unexpected_error(request: Request, err: Exception) -> JSONResponse:
    return JSONResponse({"detail": "Internal server error."}, status_code=500)


v1 = APIRouter(prefix="/v1")
v1.include_router(recommendations.router, tags=["recommendations"])
v1.include_router(regions.router, tags=["regions"])
v1.include_router(ready.router, tags=["health"])
app.include_router(v1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
