"""End-to-end worker tests for QGIS SAR & Temporal Gap-Fill Processing tasks."""

from __future__ import annotations

import importlib.util
import os
import signal
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoai.tools.sar import speckle_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = REPO_ROOT / "qgis_plugin" / "geoai" / "workers"


def _load_worker():
    if str(WORKERS_DIR) not in sys.path:
        sys.path.insert(0, str(WORKERS_DIR))
    spec = importlib.util.spec_from_file_location(
        "sar_gapfill_worker", WORKERS_DIR / "geoai_task_worker.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WORKER = _load_worker()


def _write_tif(path: Path, arr: np.ndarray, nodata=np.nan) -> str:
    data = arr[None, ...] if arr.ndim == 2 else arr
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=data.dtype,
        crs="EPSG:32648",
        transform=from_origin(500000.0, 2300000.0, 10.0, 10.0),
        nodata=nodata,
    ) as dst:
        dst.write(data)
    return str(path)


def _read_checked(path: str) -> np.ndarray:
    """Read an output raster after checking it kept the input georeferencing.

    Args:
        path: Output GeoTIFF path.

    Returns:
        The raster as a ``(bands, rows, columns)`` array.
    """
    with rasterio.open(path) as src:
        assert src.crs.to_epsg() == 32648
        assert src.transform == from_origin(500000.0, 2300000.0, 10.0, 10.0)
        return src.read()


def test_sar_and_gapfill_tasks_registered():
    for name in (
        "sar_speckle_filter",
        "sar_indices",
        "sar_flood_detection",
        "interpolate_temporal_stack",
    ):
        assert name in WORKER._TASKS


def test_sar_worker_tasks_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(WORKER, "_emit", lambda _m: None)
    rng = np.random.default_rng(7)
    vv = rng.normal(-9.0, 0.8, size=(32, 32)).astype(np.float32)
    vv[6:16, 6:16] = rng.normal(-22.0, 0.5, size=(10, 10)).astype(np.float32)
    vh = (vv - 6.0).astype(np.float32)

    vv_p = _write_tif(tmp_path / "vv.tif", vv)
    vh_p = _write_tif(tmp_path / "vh.tif", vh)

    # 1. Speckle filter
    filt_out = str(tmp_path / "vv_filt.tif")
    res_f = WORKER._task_sar_speckle_filter(
        {
            "input_path": vv_p,
            "output_path": filt_out,
            "method": "lee",
            "window_size": 5,
            "is_db": True,
        }
    )
    expected = speckle_filter(vv, method="lee", window_size=5, is_db=True)
    filtered = _read_checked(res_f["output_path"])[0]
    np.testing.assert_allclose(filtered, expected, rtol=1e-5)
    assert not np.allclose(filtered, vv)

    # 2. SAR index (RVI)
    idx_out = str(tmp_path / "rvi.tif")
    res_i = WORKER._task_sar_indices(
        {
            "vv_path": vv_p,
            "vh_path": vh_p,
            "output_path": idx_out,
            "index": "rvi",
            "is_db": True,
        }
    )
    rvi = _read_checked(res_i["output_path"])[0]
    np.testing.assert_allclose(rvi, 4.0 / (1.0 + 10**0.6), rtol=1e-4)

    # 3. SAR flood detection
    flood_out = str(tmp_path / "flood.tif")
    res_fl = WORKER._task_sar_flood_detection(
        {
            "during_flood_path": vv_p,
            "output_path": flood_out,
            "method": "threshold",
            "threshold": -16.0,
            "is_db": True,
            "speckle_method": None,
        }
    )
    assert res_fl["flood_pixels"] == 100
    mask = _read_checked(res_fl["output_path"])[0]
    expected_mask = np.zeros((32, 32), dtype=np.uint8)
    expected_mask[6:16, 6:16] = 1
    np.testing.assert_array_equal(mask, expected_mask)
    with rasterio.open(res_fl["output_path"]) as src:
        assert src.nodata == 255

    # 4. Union mode without a baseline needs separate VH thresholds
    params = {
        "during_flood_path": vv_p,
        "during_vh_path": vh_p,
        "output_path": str(tmp_path / "flood_union.tif"),
        "method": "threshold",
        "dual_pol_mode": "union",
        "threshold": -16.0,
        "grow_threshold": -15.0,
        "is_db": True,
        "speckle_method": None,
    }
    with pytest.raises(ValueError, match="vh_threshold is required"):
        WORKER._task_sar_flood_detection(params)
    res_u = WORKER._task_sar_flood_detection(
        {**params, "vh_threshold": -22.0, "vh_grow_threshold": -21.0}
    )
    assert res_u["vh_threshold_used"] == -22.0
    assert res_u["flood_pixels"] == 100


@pytest.mark.skipif(os.name == "nt", reason="Windows terminates without a signal")
def test_cancelled_task_unwinds_and_cleans_up(monkeypatch):
    """SIGTERM runs cleanup handlers and a second SIGTERM does not break them."""
    monkeypatch.setattr(WORKER, "_emit", lambda _m: None)
    original = signal.getsignal(signal.SIGTERM)
    events = []

    def _work():
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            events.append("not interrupted")
        finally:
            os.kill(os.getpid(), signal.SIGTERM)
            events.append("cleaned up")

    try:
        with pytest.raises(SystemExit):
            WORKER._run_cancellable(_work)
    finally:
        signal.signal(signal.SIGTERM, original)
    assert events == ["cleaned up"]

    assert WORKER._run_cancellable(lambda: 7) == 7
    assert signal.getsignal(signal.SIGTERM) == original


def test_temporal_gapfill_worker_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(WORKER, "_emit", lambda _m: None)
    s1 = np.full((1, 8, 8), 0.1, dtype=np.float32)
    s2 = np.full((1, 8, 8), 0.2, dtype=np.float32)
    s2[0, 3:5, 3:5] = np.nan
    s3 = np.full((1, 8, 8), 0.3, dtype=np.float32)

    p1 = _write_tif(tmp_path / "s2_20240101.tif", s1)
    p2 = _write_tif(tmp_path / "s2_20240111.tif", s2)
    p3 = _write_tif(tmp_path / "s2_20240121.tif", s3)
    out_dir = str(tmp_path / "filled")

    res = WORKER._task_interpolate_temporal_stack(
        {
            "input_paths": [p1, p2, p3],
            "output_dir": out_dir,
            "method": "linear",
            "suffix": "_filled",
        }
    )
    assert len(res["output_paths"]) == 3
    outputs = [_read_checked(path) for path in res["output_paths"]]
    np.testing.assert_allclose(outputs[0], s1)
    np.testing.assert_allclose(outputs[1], np.full((1, 8, 8), 0.2), atol=1e-4)
    np.testing.assert_allclose(outputs[2], s3)


def test_temporal_gapfill_worker_rejects_overwriting_inputs(tmp_path, monkeypatch):
    """An empty suffix in the input folder must not replace the source scenes."""
    monkeypatch.setattr(WORKER, "_emit", lambda _m: None)
    paths = [
        _write_tif(tmp_path / f"s2_2024010{day}.tif", np.full((4, 4), day, "float32"))
        for day in (1, 2)
    ]
    before = [Path(path).read_bytes() for path in paths]
    with pytest.raises(ValueError, match="would overwrite an input"):
        WORKER._task_interpolate_temporal_stack(
            {"input_paths": paths, "output_dir": str(tmp_path), "suffix": ""}
        )
    assert [Path(path).read_bytes() for path in paths] == before
