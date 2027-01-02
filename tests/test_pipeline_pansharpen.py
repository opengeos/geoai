"""Offline unit tests for PansharpenStep and PansharpenEvaluateStep."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoai.pipeline import (
    PansharpenEvaluateStep,
    PansharpenStep,
    Pipeline,
    _STEP_REGISTRY,
    load_pipeline,
)


def _write_tif(
    path: Path,
    arr: np.ndarray,
    *,
    pixel_size: float = 10.0,
    nodata: float | None = None,
) -> str:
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
        nodata=nodata,
    ) as dst:
        dst.write(data)
    return str(path)


def _make_pair(tmp_path: Path, num_bands: int = 4) -> tuple[str, str, str]:
    rng = np.random.default_rng(42)
    ms = rng.uniform(0.1, 0.8, size=(num_bands, 16, 16)).astype(np.float32)
    # Build PAN at 2x resolution matching the same spatial extent (320x320 m).
    ms_up = np.repeat(np.repeat(ms, 2, axis=1), 2, axis=2)
    pan = np.mean(ms_up[:3], axis=0).astype(np.float32)
    ms_path = _write_tif(tmp_path / "scene_ms.tif", ms, pixel_size=20.0)
    pan_path = _write_tif(tmp_path / "scene_pan.tif", pan, pixel_size=10.0)
    ref_path = _write_tif(tmp_path / "scene_ref.tif", ms_up, pixel_size=10.0)
    return ms_path, pan_path, ref_path


def test_steps_registered():
    import geoai

    assert _STEP_REGISTRY["PansharpenStep"] is PansharpenStep
    assert _STEP_REGISTRY["PansharpenEvaluateStep"] is PansharpenEvaluateStep
    assert geoai.PansharpenStep is PansharpenStep
    assert geoai.PansharpenEvaluateStep is PansharpenEvaluateStep


def test_pansharpen_step_validation():
    assert PansharpenStep().validate() == []
    assert PansharpenStep(method="hpf").validate()
    assert PansharpenStep(resampling="magic").validate()
    assert PansharpenStep(bands=[]).validate()
    assert PansharpenStep(bands=[0]).validate()
    assert PansharpenStep(method="ihs", bands=[1, 2, 3, 4]).validate()
    assert PansharpenStep(method="ihs", bands=[1, 2, 3]).validate() == []
    assert PansharpenStep(pan_band=0).validate()
    assert PansharpenStep(window_size=0).validate()
    assert PansharpenStep(window_size=None).validate() == []
    assert PansharpenStep(weights="unknown_preset").validate()
    assert PansharpenStep(weights="landsat8_rgb", bands=[1, 2, 3, 4]).validate()
    assert PansharpenStep(weights="landsat8_rgbn", bands=[1, 2, 3, 4]).validate() == []
    assert PansharpenStep(weights=[0.0, 0.0, 0.0]).validate()
    assert PansharpenStep(weights=[-0.5, 1.0]).validate()
    assert PansharpenStep(weights=[0.5, 0.5], bands=[1, 2, 3]).validate()
    assert PansharpenStep(clip_range=[1.0, 0.0]).validate()
    assert PansharpenStep(clip_range=[0.0]).validate()
    assert PansharpenStep(clip_range=[0.0, 1.0]).validate() == []
    assert PansharpenStep(output_dtype="").validate()
    assert PansharpenStep(output_dtype="not_a_dtype").validate()
    assert PansharpenStep(output_dtype="Float32").validate()
    assert PansharpenStep(output_dtype="UINT8").validate()
    assert PansharpenStep(output_dtype="complex128").validate()
    assert PansharpenStep(output_dtype="f4").validate() == []
    assert PansharpenStep(output_dtype="float32").validate() == []
    assert PansharpenStep(suffix=" ").validate()
    assert PansharpenStep(pan_key="").validate()


def test_pansharpen_evaluate_step_validation():
    assert PansharpenEvaluateStep().validate() == []
    assert PansharpenEvaluateStep(resolution_ratio=0.0).validate()
    assert PansharpenEvaluateStep(resolution_ratio=-2.0).validate()
    assert PansharpenEvaluateStep(data_range=0.0).validate()
    assert PansharpenEvaluateStep(bands=[]).validate()
    assert PansharpenEvaluateStep(suffix="").validate()
    assert PansharpenEvaluateStep(save_json=False, suffix="").validate() == []
    assert PansharpenEvaluateStep(fused_key="").validate()
    assert PansharpenEvaluateStep(reference_key="").validate()


def test_pipeline_pansharpen_and_evaluate_end_to_end(tmp_path: Path):
    ms_path, pan_path, ref_path = _make_pair(tmp_path)
    out_dir = tmp_path / "out"
    pipe = Pipeline(
        name="ps_e2e",
        steps=[
            PansharpenStep(
                method="gram_schmidt",
                weights="landsat8_rgbn",
                resampling="bilinear",
                clip_range=[0.0, 1.0],
                window_size=16,
            ),
            PansharpenEvaluateStep(resolution_ratio=2.0, data_range=1.0),
        ],
        quiet=True,
    )
    assert pipe.validate()["valid"] is True
    result = pipe.run(
        items=[
            {
                "input_path": ms_path,
                "pan_path": pan_path,
                "reference_path": ref_path,
                "output_dir": str(out_dir),
            }
        ]
    )
    assert len(result.completed) == 1
    assert len(result.failed) == 0

    item = result.completed[0]
    fused_path = Path(item["pansharpened_path"])
    report_path = Path(item["pansharpen_report_path"])
    assert fused_path.exists()
    assert report_path.exists()

    with rasterio.open(fused_path) as src:
        assert src.count == 4
        assert (src.height, src.width) == (32, 32)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    for key in ("sam", "ergas", "rmse", "psnr", "cc", "q_index", "ssim"):
        assert key in report
    assert item["pansharpen_metrics"]["valid_pixels"] == 32 * 32


def test_pansharpen_config_roundtrip(tmp_path: Path):
    cfg_path = tmp_path / "ps_pipeline.json"
    pipe = Pipeline(
        name="ps_cfg",
        steps=[
            PansharpenStep(
                method="ihs",
                bands=[1, 2, 3],
                weights="landsat8_rgb",
                clip_range=[0.0, 1.0],
            ),
            PansharpenEvaluateStep(resolution_ratio=2.0, compute_ssim=False),
        ],
    )
    pipe.to_json(str(cfg_path))
    loaded = load_pipeline(str(cfg_path))
    assert len(loaded.steps) == 2
    assert isinstance(loaded.steps[0], PansharpenStep)
    assert loaded.steps[0].method == "ihs"
    assert loaded.steps[0].bands == [1, 2, 3]
    assert loaded.steps[0].clip_range == [0.0, 1.0]
    assert isinstance(loaded.steps[1], PansharpenEvaluateStep)
    assert loaded.steps[1].resolution_ratio == 2.0
    assert loaded.steps[1].compute_ssim is False


def test_pansharpen_overwrite_guard_and_array_eval(tmp_path: Path):
    ms_path, pan_path, _ = _make_pair(tmp_path, num_bands=3)
    # Create a PAN raster whose path matches <ms_stem><suffix>.tif.
    collide_pan = tmp_path / "scene_ms_collide.tif"
    collide_pan.write_bytes(Path(pan_path).read_bytes())
    step = PansharpenStep(suffix="_collide")
    with pytest.raises(ValueError, match="overwrite"):
        step.process(
            {
                "input_path": ms_path,
                "pan_path": str(collide_pan),
                "output_dir": str(tmp_path),
            }
        )

    # Evaluate step rejects save_json=True for in-memory arrays.
    arr = np.full((3, 8, 8), 0.5, dtype=np.float32)
    eval_save = PansharpenEvaluateStep(save_json=True)
    with pytest.raises(TypeError, match="file path"):
        eval_save.process({"pansharpened_path": arr, "reference_path": arr})

    # In-memory array evaluation works when save_json=False (and converts inf PSNR to None).
    eval_mem = PansharpenEvaluateStep(save_json=False, resolution_ratio=2.0)
    out = eval_mem.process({"pansharpened_path": arr, "reference_path": arr})
    assert out["pansharpen_metrics"]["rmse"] == pytest.approx(0.0)
    assert out["pansharpen_metrics"]["psnr"] is None
    assert "pansharpen_report_path" not in out


def test_pansharpen_numpy_bands_json_roundtrip(tmp_path: Path):
    cfg_path = tmp_path / "ps_np_bands.json"
    pipe = Pipeline(
        name="ps_np",
        steps=[
            PansharpenStep(
                method="ihs",
                bands=[np.int64(1), np.int64(2), np.int64(3)],
                weights=[np.float32(0.5), np.float32(0.3), np.float32(0.2)],
                nodata=np.int64(-9999),
                output_nodata=np.float32(0.0),
                clip_range=[np.float32(0.0), np.float32(1.0)],
            ),
            PansharpenEvaluateStep(
                bands=[np.int64(1), np.int64(2), np.int64(3)],
                resolution_ratio=np.float32(2.0),
                data_range=np.float32(1.0),
            ),
        ],
    )
    assert pipe.validate()["valid"] is True
    pipe.to_json(str(cfg_path))
    loaded = load_pipeline(str(cfg_path))
    assert loaded.steps[0].bands == [1, 2, 3]
    assert all(type(b) is int for b in loaded.steps[0].bands)
    assert all(type(w) is float for w in loaded.steps[0].weights)
    assert type(loaded.steps[0].nodata) is int
    assert type(loaded.steps[0].output_nodata) is float
    assert all(type(v) is float for v in loaded.steps[0].clip_range)
    assert loaded.steps[1].bands == [1, 2, 3]
    assert all(type(b) is int for b in loaded.steps[1].bands)
    assert type(loaded.steps[1].resolution_ratio) is float
    assert type(loaded.steps[1].data_range) is float


def test_pansharpen_sidecar_overwrite_guard(tmp_path: Path):
    ms_path, pan_path, _ = _make_pair(tmp_path, num_bands=3)
    # PAN input named like an output GDAL sidecar (.ovr) must be rejected.
    sidecar_pan = tmp_path / "scene_ms_pansharpened.tif.ovr"
    sidecar_pan.write_bytes(Path(pan_path).read_bytes())
    step = PansharpenStep()
    with pytest.raises(ValueError, match="overwrite"):
        step.process(
            {
                "input_path": ms_path,
                "pan_path": str(sidecar_pan),
                "output_dir": str(tmp_path),
            }
        )
    assert sidecar_pan.exists()
