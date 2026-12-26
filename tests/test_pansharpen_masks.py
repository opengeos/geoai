"""Masked array inputs for in-memory pansharpening and evaluation."""

import numpy as np
import pytest

from geoai.tools.pansharpen import evaluate_pansharpening, pansharpen_image


def test_pansharpen_masked_integer_arrays():
    """The MS mask follows the resampling grid, while the PAN mask is native."""
    ms = np.ma.array([[999, 20], [30, 40]], mask=[[1, 0], [0, 0]], dtype=np.int16)
    pan = np.ma.array(np.arange(16).reshape(1, 4, 4), mask=False)
    pan[0, 3, 3] = np.ma.masked

    result = pansharpen_image(ms, pan, resampling="nearest", output_nodata=-1)
    expected = pansharpen_image(
        ms.astype(float).filled(np.nan),
        pan.astype(float).filled(np.nan),
        resampling="nearest",
        output_dtype="int16",
        output_nodata=-1,
    )

    assert result.dtype == np.int16
    assert np.all(result[0, :2, :2] == -1)
    assert result[0, 3, 3] == -1
    np.testing.assert_array_equal(result, expected)


def test_pansharpen_metrics_exclude_masks_and_nodata():
    """A mask in any band of either input invalidates the whole pixel."""
    reference = np.ma.array(np.arange(12).reshape(2, 2, 3), mask=False)
    fused = reference.copy()
    fused[0, 0, 1] = 100
    fused[0, 0, 1] = np.ma.masked
    fused[1, 0, 2] = 200
    reference[1, 0, 2] = np.ma.masked

    metrics = evaluate_pansharpening(fused, reference, nodata=0, compute_ssim=False)

    assert metrics["valid_pixels"] == 3
    assert metrics["rmse"] == 0.0
    with pytest.raises(ValueError, match="No jointly valid pixels"):
        evaluate_pansharpening(np.ma.masked_all((2, 3)), np.ones((2, 3)))
