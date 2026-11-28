"""GeoAI AI agents and geospatial tool collections."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "CatalogTools": ("catalog_tools", "CatalogTools"),
    "DataTools": ("data_tools", "DataTools"),
    "MapTools": ("map_tools", "MapTools"),
    "PipelineTools": ("pipeline_tools", "PipelineTools"),
    "STACTools": ("stac_tools", "STACTools"),
    "CatalogAgent": ("geo_agents", "CatalogAgent"),
    "GeoAgent": ("geo_agents", "GeoAgent"),
    "GeoAIWorkflowAgent": ("geo_agents", "GeoAIWorkflowAgent"),
    "STACAgent": ("geo_agents", "STACAgent"),
    "create_ollama_model": ("geo_agents", "create_ollama_model"),
    "create_anthropic_model": ("geo_agents", "create_anthropic_model"),
    "create_openai_model": ("geo_agents", "create_openai_model"),
    "create_gemini_model": ("geo_agents", "create_gemini_model"),
    "create_bedrock_model": ("geo_agents", "create_bedrock_model"),
    "create_minimax_model": ("geo_agents", "create_minimax_model"),
    "create_vllm_model": ("geo_agents", "create_vllm_model"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve agent classes and tool collections on attribute access."""
    if name in _LAZY_EXPORTS:
        module_rel, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(f".{module_rel}", __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))


__all__ = list(_LAZY_EXPORTS.keys())
