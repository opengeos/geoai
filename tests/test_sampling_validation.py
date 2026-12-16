"""Regression tests for spatial split input validation."""

import importlib.util
from pathlib import Path

import pytest

import geoai


def _load_sampling_module():
    """Load the dependency-free sampling module without importing geoai.utils."""
    module_path = Path(geoai.__file__).parent / "utils" / "sampling.py"
    spec = importlib.util.spec_from_file_location(
        "geoai_sampling_validation", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("invalid_ratio", [float("nan"), float("inf"), -float("inf")])
def test_create_spatial_splits_rejects_non_finite_ratios(invalid_ratio):
    sampling = _load_sampling_module()

    with pytest.raises(ValueError, match="split_ratios values must be finite"):
        sampling.create_spatial_splits(
            (0.0, 0.0, 100.0, 100.0),
            split_ratios=(invalid_ratio, 0.5, 0.5),
        )
