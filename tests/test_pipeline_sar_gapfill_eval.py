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
    _default_item_key,
    _to_json_safe,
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
    assert TemporalGapFillStep(method="cubic").validate()
    assert TemporalGapFillStep(suffix="").validate()
    assert TemporalGapFillStep(max_gap_days=0).validate()
    assert TemporalGapFillStep(nodata=float("nan")).validate() == []
    assert TemporalGapFillStep(nodata=float("inf")).validate()
    assert TemporalGapFillStep(bands=[]).validate()
    assert TemporalGapFillStep(bands=[0]).validate()
    assert TemporalGapFillStep(dates=[]).validate()
    assert TemporalGapFillStep(dates=[""]).validate()
    assert TemporalGapFillStep(dates=[float("nan")]).validate()
    assert TemporalGapFillStep(dates=["not-a-date", "2024-01-11"]).validate()
    assert TemporalGapFillStep(dates=[0, "2024-01-11"]).validate()
    assert TemporalGapFillStep(
        dates=["2024-01-01", "2024-01-11T00:00:00+00:00"]
    ).validate()
    assert (
        TemporalGapFillStep(bands=[1], dates=["2024-01-01", "2024-01-11"]).validate()
        == []
    )
    assert (
        TemporalGapFillStep(
            dates=["2024-01-01T00:00:00Z", "2024-01-11T00:00:00+00:00"]
        ).validate()
        == []
    )
    assert TemporalGapFillStep(dates=["20240101", "20240111"]).validate() == []
    assert TemporalGapFillStep(mask_type="bad").validate()
    assert SpeckleFilterStep(method="bad").validate()
    assert SpeckleFilterStep(window_size=4).validate()
    assert SpeckleFilterStep(window_size="5").validate()  # type: ignore[arg-type]
    assert SpeckleFilterStep(window_size=True).validate()  # type: ignore[arg-type]
    sp_np = SpeckleFilterStep(window_size=np.int64(3))  # type: ignore[arg-type]
    assert sp_np.validate() == []
    assert type(sp_np.window_size) is int
    assert SpeckleFilterStep(enl=0.0).validate()
    assert SpeckleFilterStep(band=0).validate()
    assert SpeckleFilterStep(nodata=float("inf")).validate()
    assert SpeckleFilterStep(suffix="").validate()
    assert SARFloodStep(method="bad").validate()
    assert SARFloodStep(dual_pol_mode="bad").validate()
    assert SARFloodStep(band=0).validate()
    assert SARFloodStep(vh_band=0).validate()
    assert SARFloodStep(threshold=float("nan")).validate()
    assert SARFloodStep(vh_threshold=float("inf")).validate()
    assert SARFloodStep(max_flood_db="bad").validate()  # type: ignore[arg-type]
    assert SARFloodStep(double_bounce_db=True).validate()  # type: ignore[arg-type]
    assert SARFloodStep(nodata=float("nan")).validate() == []
    assert SARFloodStep(double_bounce_db=0.0).validate()
    assert SARFloodStep(speckle_method="bad").validate()
    assert SARFloodStep(speckle_window=4).validate()
    assert SARFloodStep(speckle_method=None, speckle_window=4, enl=0.0).validate() == []
    assert SARFloodStep(tile_size=8).validate()
    assert SARFloodStep(min_area_pixels=-1).validate()
    assert SARFloodStep(max_hole_pixels=-1).validate()
    assert SARFloodStep(max_hole_pixels=True).validate()  # type: ignore[arg-type]
    sar_np = SARFloodStep(max_hole_pixels=np.int64(4))  # type: ignore[arg-type]
    assert sar_np.validate() == []
    assert type(sar_np.max_hole_pixels) is int
    assert SARFloodStep(enl=0.0).validate()
    assert SARFloodStep(enl=float("nan")).validate()
    assert SARFloodStep(max_slope_deg=-1.0).validate()
    assert SARFloodStep(min_bimodality=0.0).validate()
    assert SARFloodStep(suffix="").validate()
    assert SARFloodStep(method="threshold").validate()
    assert SARFloodStep(method="threshold", threshold=-16.0).validate() == []
    assert AccuracyAssessmentStep(mode="bad").validate()
    assert AccuracyAssessmentStep(band=0).validate()
    assert AccuracyAssessmentStep(num_classes=1).validate()
    assert AccuracyAssessmentStep(ignore_index=True).validate()  # type: ignore[arg-type]
    assert AccuracyAssessmentStep(ignore_index=-1).validate() == []
    assert AccuracyAssessmentStep(boundary_tolerance=-1).validate()
    assert AccuracyAssessmentStep(num_classes=2, class_names=["only_one"]).validate()
    assert AccuracyAssessmentStep(class_names=[]).validate()
    assert AccuracyAssessmentStep(class_names="land").validate()  # type: ignore[arg-type]
    assert AccuracyAssessmentStep(mode="vector", iou_threshold=0.0).validate()
    assert AccuracyAssessmentStep(mode="vector", iou_threshold="bad").validate()  # type: ignore[arg-type]
    assert AccuracyAssessmentStep(mode="raster", iou_threshold=0.0).validate() == []
    assert AccuracyAssessmentStep(save_json=True, suffix="").validate()
    assert AccuracyAssessmentStep(save_json=False, suffix="").validate() == []

    assert TemporalGapFillStep().validate() == []
    assert SpeckleFilterStep().validate() == []
    assert SARFloodStep().validate() == []
    assert AccuracyAssessmentStep().validate() == []


def test_json_safe_and_overwrite_guards(tmp_path):
    from pathlib import Path as _P

    safe = _to_json_safe({"p": _P("foo/bar.tif"), "nan": float("nan"), "tup": (1, 2)})
    assert safe == {"p": str(_P("foo/bar.tif")), "nan": None, "tup": [1, 2]}

    with pytest.raises(ValueError, match="collide"):
        _to_json_safe({1: "int", "1": "str"})

    pred_json = str(tmp_path / "pred.json")
    gt_json = str(tmp_path / "gt.json")
    gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32648").to_file(
        pred_json, driver="GeoJSON"
    )
    gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32648").to_file(
        gt_json, driver="GeoJSON"
    )
    step = AccuracyAssessmentStep(mode="vector", suffix="")
    with pytest.raises(ValueError, match="overwrite an input"):
        step.process(
            {
                "prediction_path": pred_json,
                "ground_truth_path": gt_json,
                "output_dir": str(tmp_path),
            }
        )

    sar_in = _write_tif(tmp_path / "src.tif", np.full((8, 8), -10.0, dtype=np.float32))
    sp_step = SpeckleFilterStep(suffix="")
    with pytest.raises(ValueError, match="overwrite the input raster"):
        sp_step.process({"input_path": sar_in})

    flood_step = SARFloodStep(suffix="", speckle_method=None)
    with pytest.raises(ValueError, match="overwrite"):
        flood_step.process({"input_path": sar_in})

    gap_step = TemporalGapFillStep(suffix="")
    sar_in2 = _write_tif(tmp_path / "src2.tif", np.full((8, 8), -9.0, dtype=np.float32))
    before = Path(sar_in).read_bytes()
    with pytest.raises(ValueError, match="overwrite an input"):
        gap_step.process({"input_paths": [sar_in, sar_in2]})
    assert Path(sar_in).read_bytes() == before
    with pytest.raises(TypeError, match="sequence of file paths"):
        TemporalGapFillStep().process({"input_paths": sar_in})
    with pytest.raises(TypeError, match="sequence of file paths"):
        TemporalGapFillStep().process(
            {"input_paths": [sar_in], "cloud_mask_paths": sar_in}
        )


def test_sar_flood_step_dual_pol_vh_thresholds_and_json_safe_metrics(tmp_path):
    rng = np.random.default_rng(5)
    vv = rng.normal(-9.0, 0.5, size=(24, 24)).astype(np.float32)
    vh = rng.normal(-16.0, 0.5, size=(24, 24)).astype(np.float32)
    vv[4:10, 4:10] = -22.0
    vh[4:10, 12:18] = -28.0
    vv_p = _write_tif(tmp_path / "dp_vv.tif", vv)
    vh_p = _write_tif(tmp_path / "dp_vh.tif", vh)

    step = SARFloodStep(
        method="threshold",
        threshold=-16.0,
        vh_threshold=-23.0,
        dual_pol_mode="union",
        is_db=True,
        speckle_method=None,
        export_vector=False,
    )
    out = step.process(
        {
            "input_path": vv_p,
            "during_vh_path": vh_p,
            "output_dir": str(tmp_path / "dp_out"),
        }
    )
    assert "flood_vector_path" not in out
    assert out["flood_metrics"]["dual_pol_mode"] == "union"
    assert out["flood_metrics"]["flood_pixels"] == 72
    json.dumps(out["flood_metrics"], allow_nan=False)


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

    gap_pipe = Pipeline(
        steps=[TemporalGapFillStep(method="linear")], max_workers=1, quiet=True
    )
    gap_res = gap_pipe.run(
        items=[{"input_paths": [p1, p2, p3], "output_dir": str(tmp_path / "filled")}]
    )
    assert len(gap_res.completed) == 1
    out_item = gap_res.completed[0]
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

    pred_gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32648")
    gt_gdf = gpd.GeoDataFrame(geometry=[box(1, 0, 11, 10)], crs="EPSG:32648")
    with pytest.raises(TypeError, match="save_json=True requires"):
        AccuracyAssessmentStep(mode="vector", save_json=True).process(
            {"prediction_path": pred_gdf, "ground_truth_path": gt_gdf}
        )
    gdf_res = AccuracyAssessmentStep(mode="vector", save_json=False).process(
        {"prediction_path": pred_gdf, "ground_truth_path": gt_gdf}
    )
    assert gdf_res["accuracy_report"]["tp"] == 1


def test_temporal_checkpoint_keys_and_shared_first_scene(tmp_path):
    s1 = np.full((1, 8, 8), 0.1, dtype=np.float32)
    s2 = np.full((1, 8, 8), 0.2, dtype=np.float32)
    s2[0, 2:4, 2:4] = np.nan
    s3 = np.full((1, 8, 8), 0.3, dtype=np.float32)
    s4 = np.full((1, 8, 8), 0.5, dtype=np.float32)

    p1 = _write_tif(tmp_path / "s2_20240101.tif", s1)
    p2 = _write_tif(tmp_path / "s2_20240111.tif", s2)
    p3 = _write_tif(tmp_path / "s2_20240121.tif", s3)
    p4 = _write_tif(tmp_path / "s2_20240131.tif", s4)

    ckpt_dir = str(tmp_path / "ckpts")
    items = [
        {"input_paths": [p1, p2, p3], "output_dir": str(tmp_path / "out_a")},
        # Same first scene, different later scene
        {"input_paths": [p1, p2, p4], "output_dir": str(tmp_path / "out_b")},
        # Same input_paths, different output_dir and dates
        {
            "input_paths": [p1, p2, p3],
            "dates": ["2024-01-01", "2024-01-11", "2024-01-21"],
            "output_dir": str(tmp_path / "out_c"),
        },
        # input_path present alongside input_paths must not mask stack identity
        {
            "input_path": p1,
            "input_paths": [p1, p2, p4],
            "output_dir": str(tmp_path / "out_d"),
        },
    ]
    pipe = Pipeline(
        steps=[TemporalGapFillStep(method="linear")],
        max_workers=1,
        checkpoint_dir=ckpt_dir,
        quiet=True,
    )
    res1 = pipe.run(items=items)
    assert len(res1.completed) == 4
    assert len(res1.skipped) == 0
    for out_item in res1.completed:
        assert len(out_item["filled_paths"]) == 3

    res2 = pipe.run(items=items)
    assert len(res2.completed) == 0
    assert len(res2.skipped) == 4

    # Isolated key-identity assertions (no shared-output collision needed)
    fn = pipe.item_key_fn
    out_same = str(tmp_path / "same_out")
    assert fn(
        {
            "input_paths": [p1, p2, p3],
            "dates": ["2024-01-01", "2024-01-11", "2024-01-21"],
            "output_dir": out_same,
        }
    ) != fn(
        {
            "input_paths": [p1, p2, p3],
            "dates": ["2024-01-01", "2024-01-15", "2024-01-21"],
            "output_dir": out_same,
        }
    )
    # Numeric offsets vs ISO calendar date strings must not collide
    assert fn(
        {
            "input_paths": [p1, p2, p3],
            "dates": [20240130, 20240131, 20240201],
            "output_dir": out_same,
        }
    ) != fn(
        {
            "input_paths": [p1, p2, p3],
            "dates": ["20240130", "20240131", "20240201"],
            "output_dir": out_same,
        }
    )
    # Equivalent datetime and ISO string dates must produce identical keys
    from datetime import datetime

    assert fn(
        {
            "input_paths": [p1, p2, p3],
            "dates": [
                datetime(2024, 1, 1),
                datetime(2024, 1, 11),
                datetime(2024, 1, 21),
            ],
            "output_dir": out_same,
        }
    ) == fn(
        {
            "input_paths": [p1, p2, p3],
            "dates": ["2024-01-01", "2024-01-11", "2024-01-21"],
            "output_dir": out_same,
        }
    )
    # Explicit input_path must not mask distinct temporal stacks
    assert fn(
        {"input_path": p1, "input_paths": [p1, p2, p3], "output_dir": out_same}
    ) != fn({"input_path": p1, "input_paths": [p1, p2, p4], "output_dir": out_same})
    # Custom input_key / cloud_masks_key supported automatically
    custom_pipe = Pipeline(
        steps=[TemporalGapFillStep(input_key="stack", cloud_masks_key="masks")],
        max_workers=1,
        quiet=True,
    )
    assert custom_pipe.item_key_fn(
        {"stack": [p1, p2], "masks": ["m1", "m2"]}
    ) != custom_pipe.item_key_fn({"stack": [p1, p2], "masks": ["m1", "m3"]})
    # Legacy items without TemporalGapFillStep keep raw input_path key (incl. scalar dates)
    assert (
        _default_item_key({"input_path": p1, "input_paths": [p1, p2], "dates": 2024})
        == p1
    )
    # Items without an input path are keyed by their contents
    assert _default_item_key({"prediction_path": "a"}) != _default_item_key(
        {"prediction_path": "b"}
    )

    # Changing step-level config (method, suffix, dates) resets checkpoint via _config_hash
    cfg_ckpt_dir = str(tmp_path / "cfg_ckpts")
    step_a = TemporalGapFillStep(
        method="linear",
        suffix="_filled",
        dates=["2024-01-01", "2024-01-11", "2024-01-21"],
    )
    pipe_a = Pipeline(
        steps=[step_a], max_workers=1, checkpoint_dir=cfg_ckpt_dir, quiet=True
    )
    cfg_items = [{"input_paths": [p1, p2, p3], "output_dir": str(tmp_path / "cfg_out")}]
    assert len(pipe_a.run(items=cfg_items).completed) == 1
    assert len(pipe_a.run(items=cfg_items).skipped) == 1

    pipe_b = Pipeline(
        steps=[
            TemporalGapFillStep(
                method="nearest",
                suffix="_filled",
                dates=["2024-01-01", "2024-01-11", "2024-01-21"],
            )
        ],
        max_workers=1,
        checkpoint_dir=cfg_ckpt_dir,
        quiet=True,
    )
    assert len(pipe_b.run(items=cfg_items).completed) == 1


def test_temporal_stack_fs_alias_probe_disambiguates_before_write(
    tmp_path, monkeypatch
):
    """Simulate a normalization-insensitive FS where os.open raises FileExistsError."""
    import os as _os

    s1 = np.full((1, 4, 4), 1.0, dtype=np.float32)
    s2 = np.full((1, 4, 4), 2.0, dtype=np.float32)
    p1 = _write_tif(tmp_path / "scene_a.tif", s1)
    p2 = _write_tif(tmp_path / "scene_b.tif", s2)
    out_dir = tmp_path / "probe_out"

    real_open = _os.open
    probe_calls = 0

    def fake_open(path, flags, mode=0o777, *args, **kwargs):
        nonlocal probe_calls
        if "_probe_" in str(path):
            probe_calls += 1
            if probe_calls == 2:
                raise FileExistsError("Simulated APFS NFC/NFD alias collision")
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(_os, "open", fake_open)
    step = TemporalGapFillStep(method="linear")
    out = step.process({"input_paths": [p1, p2], "output_dir": str(out_dir)})
    names = [Path(p).name for p in out["filled_paths"]]
    assert names == ["0000_scene_a_filled.tif", "0001_scene_b_filled.tif"]
    assert all(Path(p).exists() for p in out["filled_paths"])


def test_accuracy_only_pipeline_runs_and_resumes(tmp_path):
    """Items with only prediction/ground-truth keys need no item_key_fn."""
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    gt = _write_tif(tmp_path / "gt.tif", mask, nodata=255)
    items = [
        {
            "prediction_path": _write_tif(tmp_path / f"p{i}.tif", mask, nodata=255),
            "ground_truth_path": gt,
            "output_dir": str(tmp_path / "out"),
        }
        for i in range(2)
    ]
    pipe = Pipeline(
        steps=[AccuracyAssessmentStep()],
        checkpoint_dir=str(tmp_path / "ckpt"),
        quiet=True,
    )
    result = pipe.run(items=items)
    assert [i["accuracy_report"]["overall_accuracy"] for i in result.completed] == [
        1.0,
        1.0,
    ]
    assert len(pipe.run(items=items).skipped) == 2


def test_gap_fill_dates_from_yaml_and_datetime_round_trip(tmp_path):
    """Unquoted YAML dates and datetime objects both work and serialize."""
    pytest.importorskip("yaml")
    from datetime import datetime

    paths = [
        _write_tif(tmp_path / f"{name}.tif", np.full((4, 4), value, dtype=np.float32))
        for name, value in (("a", 0.0), ("b", np.nan), ("c", 4.0))
    ]
    cfg = tmp_path / "gap.yaml"
    cfg.write_text(
        "name: gap\nquiet: true\nsteps:\n- type: TemporalGapFillStep\n"
        "  dates: [2024-01-01, 2024-01-04, 2024-01-05]\n",
        encoding="utf-8",
    )
    pipe = load_pipeline(str(cfg))
    assert pipe.validate()["errors"] == []
    result = pipe.run(
        items=[{"input_paths": paths, "output_dir": str(tmp_path / "out")}]
    )
    assert result.failed == []
    with rasterio.open(result.completed[0]["filled_paths"][1]) as src:
        assert np.allclose(src.read(1), 3.0)

    json_cfg = str(tmp_path / "gap.json")
    Pipeline([TemporalGapFillStep(dates=[datetime(2024, 1, 1)])]).to_json(json_cfg)
    assert load_pipeline(json_cfg).steps[0].dates == ["2024-01-01T00:00:00"]


def test_steps_exported_from_package():
    """The new steps are available from the top-level package."""
    import geoai

    assert geoai.TemporalGapFillStep is TemporalGapFillStep
    assert geoai.SpeckleFilterStep is SpeckleFilterStep
    assert geoai.SARFloodStep is SARFloodStep
    assert geoai.AccuracyAssessmentStep is AccuracyAssessmentStep
