"""FastAPI app: recommendations, regions, health and readiness."""

import logging
import os
from contextlib import asynccontextmanager
from importlib.metadata import version

from carbonsight_core.config import Config
from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from carbonsight_api.auth import Authenticator, load_keys
from carbonsight_api.deps import get_registry
from carbonsight_api.limits import BodyLimit
from carbonsight_api.refresh import ServerData, start_refreshing
from carbonsight_api.routes import ready, recommendations, regions


@asynccontextmanager
async def refresh_while_serving(app: FastAPI):
    tasks = start_refreshing(app.state.data, Config.from_env())
    yield
    for task in tasks:
        task.cancel()


app = FastAPI(
    lifespan=refresh_while_serving,
    title="CarbonSight API (experimental)",
    description="Experimental: it may change. Do not expose it to the internet.",
    version=version("carbonsight"),
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.state.auth = Authenticator(load_keys(os.environ.get("CARBONSIGHT_API_KEYS", "")))
app.state.data = ServerData(get_registry())

_log = logging.getLogger("carbonsight_api")
_log.setLevel(logging.INFO)
_log.addHandler(logging.StreamHandler())


@app.middleware("http")
async def require_key(request: Request, call_next):
    """Everything but ``/health`` needs a key. This runs before the body is read."""
    if request.scope["path"] == "/health":
        return await call_next(request)
    ip = request.client.host if request.client else "unknown"
    owner = request.app.state.auth.authorize(request.headers.get("Authorization"), ip)
    if not isinstance(owner, str):
        return owner
    status = 500  # an unhandled error passes through here as an exception
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        _log.info("accepted status=%s owner=%s", status, owner)


# Added after the key check, so that it runs before it.
app.add_middleware(BodyLimit)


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


@v1.get("/openapi.json", include_in_schema=False)
def openapi_schema() -> dict:
    return app.openapi()


app.include_router(v1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
