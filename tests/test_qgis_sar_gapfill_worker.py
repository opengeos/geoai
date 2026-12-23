"""End-to-end worker tests for QGIS SAR & Temporal Gap-Fill Processing tasks."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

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
    assert Path(res_f["output_path"]).exists()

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
    assert Path(res_i["output_path"]).exists()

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
    assert Path(res_fl["output_path"]).exists()
    assert res_fl["flood_pixels"] == 100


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
    with rasterio.open(res["output_paths"][1]) as src:
        filled = src.read(1)
    assert np.allclose(filled[3:5, 3:5], 0.2, atol=1e-4)
