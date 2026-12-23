"""Tests for SAR, Temporal Gap-Fill, and Accuracy Assessment pipeline steps."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from geoai.pipeline import (
    AccuracyAssessmentStep,
    Pipeline,
    SARFloodStep,
    SpeckleFilterStep,
    TemporalGapFillStep,
    load_pipeline,
)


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


def test_step_validation():
    assert TemporalGapFillStep(method="bad").validate()
    assert TemporalGapFillStep(mask_type="bad").validate()
    assert SpeckleFilterStep(method="bad").validate()
    assert SpeckleFilterStep(window_size=4).validate()
    assert SARFloodStep(method="bad").validate()
    assert SARFloodStep(dual_pol_mode="bad").validate()
    assert AccuracyAssessmentStep(mode="bad").validate()
    assert AccuracyAssessmentStep(iou_threshold=0.0).validate()

    assert TemporalGapFillStep().validate() == []
    assert SpeckleFilterStep().validate() == []
    assert SARFloodStep().validate() == []
    assert AccuracyAssessmentStep().validate() == []


def test_sar_speckle_flood_and_raster_accuracy_pipeline(tmp_path):
    rng = np.random.default_rng(11)
    vv = rng.normal(-9.0, 0.7, size=(32, 32)).astype(np.float32)
    vv[8:18, 8:18] = rng.normal(-22.0, 0.5, size=(10, 10)).astype(np.float32)
    gt = np.zeros((32, 32), dtype=np.uint8)
    gt[8:18, 8:18] = 1

    vv_path = _write_tif(tmp_path / "scene.tif", vv)
    gt_path = _write_tif(tmp_path / "gt.tif", gt, nodata=255)
    out_dir = str(tmp_path / "out")

    pipe = Pipeline(
        steps=[
            SpeckleFilterStep(method="lee", window_size=3, is_db=True),
            SARFloodStep(
                input_key="filtered_path",
                method="threshold",
                threshold=-16.0,
                is_db=True,
                speckle_method=None,
            ),
            AccuracyAssessmentStep(
                mode="raster",
                prediction_key="flood_mask_path",
                ground_truth_key="gt_path",
                num_classes=2,
                class_names=["land", "water"],
                ignore_index=255,
                boundary_tolerance=1,
            ),
        ],
        max_workers=1,
        quiet=True,
    )
    res = pipe.run(
        items=[{"input_path": vv_path, "gt_path": gt_path, "output_dir": out_dir}]
    )
    assert len(res.completed) == 1
    item = res.completed[0]
    assert Path(item["filtered_path"]).exists()
    assert Path(item["flood_mask_path"]).exists()
    assert Path(item["accuracy_report_path"]).exists()
    assert item["accuracy_report"]["overall_accuracy"] > 0.95

    # Round-trip JSON config serialization
    cfg_path = str(tmp_path / "sar_pipe.json")
    pipe.to_json(cfg_path)
    loaded = load_pipeline(cfg_path)
    assert len(loaded.steps) == 3
    assert isinstance(loaded.steps[0], SpeckleFilterStep)
    assert isinstance(loaded.steps[1], SARFloodStep)
    assert isinstance(loaded.steps[2], AccuracyAssessmentStep)


def test_temporal_gapfill_and_vector_accuracy_steps(tmp_path):
    s1 = np.full((1, 8, 8), 0.1, dtype=np.float32)
    s2 = np.full((1, 8, 8), 0.2, dtype=np.float32)
    s2[0, 2:4, 2:4] = np.nan
    s3 = np.full((1, 8, 8), 0.3, dtype=np.float32)

    p1 = _write_tif(tmp_path / "s2_20240101.tif", s1)
    p2 = _write_tif(tmp_path / "s2_20240111.tif", s2)
    p3 = _write_tif(tmp_path / "s2_20240121.tif", s3)

    gap_step = TemporalGapFillStep(method="linear")
    out_item = gap_step.process(
        {"input_paths": [p1, p2, p3], "output_dir": str(tmp_path / "filled")}
    )
    assert len(out_item["filled_paths"]) == 3
    with rasterio.open(out_item["filled_paths"][1]) as src:
        assert np.allclose(src.read(1)[2:4, 2:4], 0.2, atol=1e-4)

    pred_gpkg = str(tmp_path / "pred.gpkg")
    gt_gpkg = str(tmp_path / "gt.gpkg")
    gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32648").to_file(
        pred_gpkg, driver="GPKG"
    )
    gpd.GeoDataFrame(geometry=[box(1, 0, 11, 10)], crs="EPSG:32648").to_file(
        gt_gpkg, driver="GPKG"
    )

    eval_step = AccuracyAssessmentStep(mode="vector", iou_threshold=0.5)
    ev_item = eval_step.process(
        {
            "prediction_path": pred_gpkg,
            "ground_truth_path": gt_gpkg,
            "output_dir": str(tmp_path / "eval_out"),
        }
    )
    assert ev_item["accuracy_report"]["tp"] == 1
    saved = json.loads(
        Path(ev_item["accuracy_report_path"]).read_text(encoding="utf-8")
    )
    assert saved["f1"] == pytest.approx(1.0)
