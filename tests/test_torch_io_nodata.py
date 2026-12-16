"""Regression tests for raster metadata helpers."""

import numpy as np
import pytest

from geoai._torch_io import _clear_incompatible_nodata


def test_clear_incompatible_numpy_float_nodata_for_integer_dtype():
    """NumPy floating scalars must satisfy integer dtype constraints."""
    for nodata in (np.float32(np.nan), np.float32(1.5)):
        metadata = {"nodata": nodata}
        _clear_incompatible_nodata(metadata, "uint8")
        assert metadata["nodata"] is None

    metadata = {"nodata": np.float32(255.0)}
    _clear_incompatible_nodata(metadata, "uint8")
    assert metadata["nodata"] == np.float32(255.0)


def test_clear_incompatible_extended_precision_fractional_nodata():
    """Do not round a longdouble fraction through Python float precision."""
    nodata = np.longdouble(2**53) + np.longdouble("0.5")
    if nodata.is_integer():
        pytest.skip("np.longdouble has no precision beyond float64 on this platform")

    metadata = {"nodata": nodata}
    _clear_incompatible_nodata(metadata, "uint64")

    assert metadata["nodata"] is None
