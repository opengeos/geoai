"""End-to-end worker tests for QGIS Pansharpening Processing tasks."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = REPO_ROOT / "qgis_plugin" / "geoai" / "workers"


def _load_worker():
    if str(WORKERS_DIR) not in sys.path:
        sys.path.insert(0, str(WORKERS_DIR))
    spec = importlib.util.spec_from_file_location(
        "pansharpen_worker", WORKERS_DIR / "geoai_task_worker.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WORKER = _load_worker()


def _write_tif(path: Path, arr: np.ndarray, pixel_size: float) -> str:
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
        transform=from_origin(500000.0, 2300000.0, pixel_size, pixel_size),
    ) as dst:
        dst.write(data)
    return str(path)


def test_worker_pansharpen_and_evaluate(tmp_path: Path):
    assert "pansharpen_image" in WORKER._TASKS
    assert "evaluate_pansharpening" in WORKER._TASKS

    rng = np.random.default_rng(11)
    ms = rng.uniform(0.1, 0.8, size=(4, 12, 12)).astype(np.float32)
    ms_up = np.repeat(np.repeat(ms, 2, axis=1), 2, axis=2)
    pan = np.mean(ms_up[:3], axis=0).astype(np.float32)

    ms_path = _write_tif(tmp_path / "ms.tif", ms, 20.0)
    pan_path = _write_tif(tmp_path / "pan.tif", pan, 10.0)
    ref_path = _write_tif(tmp_path / "ref.tif", ms_up, 10.0)
    out_path = str(tmp_path / "fused.tif")
    out_json = str(tmp_path / "metrics.json")

    res = WORKER._TASKS["pansharpen_image"](
        {
            "ms_path": ms_path,
            "pan_path": pan_path,
            "output_path": out_path,
            "method": "gram_schmidt",
            "weights": "landsat8_rgbn",
            "resampling": "bilinear",
            "window_size": None,
            "clip_range": [0.0, 1.0],
        }
    )
    assert res["output_path"] == out_path
    with rasterio.open(out_path) as src:
        assert src.count == 4
        assert (src.height, src.width) == (24, 24)

    metrics = WORKER._TASKS["evaluate_pansharpening"](
        {
            "fused_path": out_path,
            "reference_path": ref_path,
            "resolution_ratio": 2.0,
            "data_range": 1.0,
            "output_json": out_json,
        }
    )
    assert metrics["output_json"] == out_json
    saved = json.loads(Path(out_json).read_text(encoding="utf-8"))
    for key in ("sam", "ergas", "rmse", "psnr", "cc", "q_index", "ssim"):
        assert key in saved
    assert saved["valid_pixels"] == 24 * 24

    with pytest.raises(ValueError):
        WORKER._TASKS["pansharpen_image"](
            {
                "ms_path": ms_path,
                "pan_path": pan_path,
                "output_path": ms_path,
            }
        )

    # Atomic JSON write must preserve the existing report if replacing fails.
    sentinel = Path(out_json).read_text(encoding="utf-8")
    acc_mod = WORKER._accuracy_utils
    real_replace = acc_mod.os.replace
    seen_tmp: list[str] = []

    def _fail_replace(src, dst):
        seen_tmp.append(str(src))
        assert str(src) != str(dst)
        raise RuntimeError("boom")

    acc_mod.os.replace = _fail_replace
    try:
        with pytest.raises(RuntimeError, match="boom"):
            WORKER._TASKS["evaluate_pansharpening"](
                {
                    "fused_path": out_path,
                    "reference_path": ref_path,
                    "resolution_ratio": 2.0,
                    "data_range": 1.0,
                    "output_json": out_json,
                }
            )
    finally:
        acc_mod.os.replace = real_replace
    assert len(seen_tmp) == 1
    assert not Path(seen_tmp[0]).exists()
    assert Path(out_json).read_text(encoding="utf-8") == sentinel
