"""GeoAI Tools: utility functions and integrations for geospatial AI workflows.

This subpackage uses PEP 562 lazy loading via ``__getattr__`` so importing
``geoai.tools`` does not eagerly import optional or heavy dependencies such
as PyTorch or OmegaConf (used by ``geoai.tools.sr``).
"""

import importlib
import importlib.util
import sys

_LAZY_IMPORTS = {
    # MultiClean integration (optional dependency)
    "clean_segmentation_mask": "multiclean",
    "clean_raster": "multiclean",
    "clean_raster_batch": "multiclean",
    "compare_masks": "multiclean",
    "check_multiclean_available": "multiclean",
    # OmniCloudMask integration (optional dependency)
    "predict_cloud_mask": "cloudmask",
    "predict_cloud_mask_from_raster": "cloudmask",
    "predict_cloud_mask_batch": "cloudmask",
    "calculate_cloud_statistics": "cloudmask",
    "create_cloud_free_mask": "cloudmask",
    "check_omnicloudmask_available": "cloudmask",
    "CLEAR": "cloudmask",
    "THICK_CLOUD": "cloudmask",
    "THIN_CLOUD": "cloudmask",
    "CLOUD_SHADOW": "cloudmask",
    # Super Resolution integration (optional dependency; requires torch/omegaconf)
    "super_resolution": "sr",
    "plot_sr_comparison": "sr",
    "plot_sr_uncertainty": "sr",
    # Time-series analysis utilities
    "validate_temporal_stack": "timeseries",
    "create_temporal_composite": "timeseries",
    "create_cloud_free_composite": "timeseries",
    "calculate_spectral_index_timeseries": "timeseries",
    "detect_change": "timeseries",
    "calculate_temporal_statistics": "timeseries",
    "interpolate_temporal_stack": "timeseries",
    "extract_dates_from_filenames": "timeseries",
    "sort_by_date": "timeseries",
    "COMPOSITE_METHODS": "timeseries",
    "SPECTRAL_INDICES": "timeseries",
    "CHANGE_METHODS": "timeseries",
    "INTERPOLATION_METHODS": "timeseries",
    "TEMPORAL_STATISTICS": "timeseries",
    "SENTINEL2_DATE_PATTERN": "timeseries",
    "LANDSAT_DATE_PATTERN": "timeseries",
    "GENERIC_DATE_PATTERN": "timeseries",
    # SAR processing and flood mapping utilities
    "linear_to_db": "sar",
    "db_to_linear": "sar",
    "speckle_filter": "sar",
    "calculate_sar_indices": "sar",
    "detect_sar_flood": "sar",
    "SPECKLE_METHODS": "sar",
    "SAR_INDICES": "sar",
    "FLOOD_METHODS": "sar",
    "DUAL_POL_MODES": "sar",
    # Pansharpening and spectral-fidelity evaluation utilities
    "pansharpen_image": "pansharpen",
    "evaluate_pansharpening": "pansharpen",
    "PANSHARPEN_METHODS": "pansharpen",
    "RESAMPLING_METHODS": "pansharpen",
    "SENSOR_WEIGHTS": "pansharpen",
    # Spectral and hyperspectral preprocessing utilities
    "savitzky_golay_smooth": "spectral",
    "continuum_removal": "spectral",
    "spectral_derivative": "spectral",
    "dark_object_subtraction": "spectral",
    "SPECTRAL_DERIVATIVE_ORDERS": "spectral",
    "DOS_METHODS": "spectral",
}

_LAZY_SUBMODULES = {
    "multiclean",
    "cloudmask",
    "sr",
    "timeseries",
    "sar",
    "pansharpen",
    "spectral",
}

# Top-level non-optional dependencies required just to import each submodule.
# Checked via importlib.util.find_spec without importing the dependency so
# `import geoai.tools` stays lazy while `from geoai.tools import *` omits
# integrations whose required top-level dependencies are absent.
_SUBMODULE_REQUIRED_DEPS = {
    "multiclean": ("numpy",),
    "cloudmask": ("numpy",),
    "sr": ("torch", "omegaconf", "rasterio", "requests"),
    "timeseries": ("numpy",),
    # Core conversions/indices require numpy only; scipy & rasterio are lazy-imported where used.
    "sar": ("numpy",),
    "pansharpen": ("numpy",),
    "spectral": ("numpy",),
}


def _module_spec_available(module_name: str) -> bool:
    """Return True if *module_name* is importable without importing it."""
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _submodule_available(submod_name: str) -> bool:
    """Return True if *submod_name* and its required top-level deps exist."""
    full_name = f"{__name__}.{submod_name}"
    if full_name in sys.modules and sys.modules[full_name] is None:
        return False
    deps = _SUBMODULE_REQUIRED_DEPS.get(submod_name, ())
    return all(_module_spec_available(dep) for dep in deps)


__all__ = [
    name
    for name, submod_name in _LAZY_IMPORTS.items()
    if _submodule_available(submod_name)
]


def __getattr__(name: str):
    """Lazily resolve tool submodules and symbols on first access."""
    if name in _LAZY_SUBMODULES:
        try:
            mod = importlib.import_module(f".{name}", __name__)
        except (ImportError, OSError) as exc:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r} "
                f"(failed to import {__name__}.{name}: {exc})"
            ) from exc
        globals()[name] = mod
        return mod

    if name in _LAZY_IMPORTS:
        submod_name = _LAZY_IMPORTS[name]
        try:
            mod = importlib.import_module(f".{submod_name}", __name__)
        except (ImportError, OSError) as exc:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r} "
                f"(failed to import {__name__}.{submod_name}: {exc})"
            ) from exc
        val = getattr(mod, name)
        globals()[name] = val
        return val

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """List all public attributes including lazily-loaded symbols."""
    return sorted(set(globals().keys()) | set(_LAZY_IMPORTS.keys()) | _LAZY_SUBMODULES)
