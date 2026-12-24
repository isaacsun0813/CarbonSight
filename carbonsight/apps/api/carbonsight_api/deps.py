"""Shared FastAPI dependencies."""

from carbonsight_core.mapping.registry import DEFAULT_REGISTRY_PATH, Registry


def get_registry() -> Registry:
    registry = Registry()
    registry.load_json(DEFAULT_REGISTRY_PATH)
    return registry
