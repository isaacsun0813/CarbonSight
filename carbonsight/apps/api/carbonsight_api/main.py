"""FastAPI app: recommendations, runs, regions, mappings revalidate."""

from importlib.metadata import version

from fastapi import FastAPI

from carbonsight_api.routes import mappings, recommendations, regions, runs

app = FastAPI(title="CarbonSight API", version=version("carbonsight"))

app.include_router(recommendations.router, prefix="/v1", tags=["recommendations"])
app.include_router(runs.router, prefix="/v1", tags=["runs"])
app.include_router(regions.router, prefix="/v1", tags=["regions"])
app.include_router(mappings.router, prefix="/v1", tags=["mappings"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
