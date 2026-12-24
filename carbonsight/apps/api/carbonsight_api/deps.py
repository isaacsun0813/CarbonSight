"""Shared FastAPI dependencies."""

from carbonsight_core.config import Config
from carbonsight_core.mapping.registry import DEFAULT_REGISTRY_PATH, Registry
from fastapi import HTTPException


def get_registry() -> Registry:
    registry = Registry()
    registry.load_json(DEFAULT_REGISTRY_PATH)
    return registry


def require_watttime_config() -> Config:
    """The configuration, or a 503 if it has no WattTime login."""
    config = Config.from_env()
    if not config.watttime_username or not config.watttime_password:
        raise HTTPException(status_code=503, detail="Set WATTTIME_USERNAME and WATTTIME_PASSWORD.")
    return config
