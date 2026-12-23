"""End-to-end worker tests for QGIS Accuracy Assessment (#1104)."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = REPO_ROOT / "qgis_plugin" / "geoai" / "workers"


def _load_worker():
    if str(WORKERS_DIR) not in sys.path:
        sys.path.insert(0, str(WORKERS_DIR))
    path = WORKERS_DIR / "geoai_task_worker.py"
    spec = importlib.util.spec_from_file_location("issue_1104_worker", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WORKER = _load_worker()


def test_accuracy_tasks_are_registered():
    assert (
        WORKER._TASKS["compute_confusion_matrix_report"]
        is WORKER._task_compute_confusion_matrix_report
    )
    assert (
        WORKER._TASKS["evaluate_vector_predictions"]
        is WORKER._task_evaluate_vector_predictions
    )


def test_raster_accuracy_worker_with_multiband_probs_and_alignment(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(WORKER, "_emit", lambda _msg: None)
    transform = from_origin(500000.0, 2300000.0, 10.0, 10.0)
    gt = np.array(
        [[0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1], [0, 0, 1, 1]], dtype=np.uint8
    )
    pred = np.array(
        [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.uint8
    )
    probs = np.stack(
        [
            np.where(pred == 0, 0.9, 0.1).astype(np.float32),
            np.where(pred == 1, 0.9, 0.1).astype(np.float32),
        ],
        axis=0,
    )

    def _write_tif(name, arr, x0=500000.0):
        path = str(tmp_path / name)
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
            transform=from_origin(x0, 2300000.0, 10.0, 10.0),
        ) as dst:
            dst.write(data)
        return path

    gt_path = _write_tif("gt.tif", gt)
    pred_path = _write_tif("pred.tif", pred)
    prob_path = _write_tif("probs.tif", probs)
    out_json = str(tmp_path / "raster_report.json")
    out_csv = str(tmp_path / "raster_report.csv")

    res = WORKER._task_compute_confusion_matrix_report(
        {
            "ground_truth_path": gt_path,
            "prediction_path": pred_path,
            "probabilities_path": prob_path,
            "num_classes": 2,
            "class_names": ["bg", "water"],
            "boundary_tolerance": 1,
            "n_bins": 5,
            "output_json": out_json,
            "output_csv": out_csv,
        }
    )
    report = res["report"]
    assert report["confusion_matrix"] == [[8, 0], [2, 6]]
    assert report["overall_accuracy"] == pytest.approx(14.0 / 16.0)
    assert report["ece"] is not None
    assert Path(out_json).exists()
    assert Path(out_csv).exists()
    parsed = json.loads(Path(out_json).read_text(encoding="utf-8"))
    assert parsed["class_names"] == ["bg", "water"]
    with open(out_csv, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3

    # Misaligned probability raster is rejected
    bad_prob = _write_tif("bad_prob.tif", probs, x0=500020.0)
    with pytest.raises(ValueError, match="transform mismatch"):
        WORKER._task_compute_confusion_matrix_report(
            {
                "ground_truth_path": gt_path,
                "prediction_path": pred_path,
                "probabilities_path": bad_prob,
            }
        )


def test_vector_accuracy_worker_sublayers_where_and_diagnostic(tmp_path, monkeypatch):
    monkeypatch.setattr(WORKER, "_emit", lambda _msg: None)
    gpkg = str(tmp_path / "eval.gpkg")
    pred_gdf = gpd.GeoDataFrame(
        {"cls": ["building", "building", "road"]},
        geometry=[
            box(0, 0, 10, 10),  # TP
            box(50, 50, 60, 60),  # FP
            box(100, 100, 110, 110),  # filtered out by where
        ],
        crs="EPSG:32648",
    )
    gt_gdf = gpd.GeoDataFrame(
        {"gt_cls": ["building", "building"]},
        geometry=[
            box(1, 0, 11, 10),  # TP
            box(80, 80, 90, 90),  # FN
        ],
        crs="EPSG:32648",
    )
    pred_gdf.to_file(gpkg, layer="pred", driver="GPKG")
    gt_gdf.to_file(gpkg, layer="gt", driver="GPKG")

    out_json = str(tmp_path / "vec_report.json")
    out_csv = str(tmp_path / "vec_report.csv")
    out_diag = str(tmp_path / "diag.gpkg")

    res = WORKER._task_evaluate_vector_predictions(
        {
            "pred_path": gpkg,
            "pred_layer": "pred",
            "pred_where": "cls = 'building'",
            "gt_path": gpkg,
            "gt_layer": "gt",
            "iou_threshold": 0.5,
            "pred_class_col": "cls",
            "gt_class_col": "gt_cls",
            "compute_hausdorff": True,
            "output_json": out_json,
            "output_csv": out_csv,
            "output_diagnostic_vector": out_diag,
        }
    )
    report = res["report"]
    assert report["tp"] == 1
    assert report["fp"] == 1
    assert report["fn"] == 1
    assert "matches" not in report

    diag = gpd.read_file(out_diag)
    assert sorted(diag["status"].tolist()) == ["FN", "FP", "TP"]
    assert Path(out_json).exists()
    assert Path(out_csv).exists()

    # Standalone subprocess protocol check
    worker_script = str(WORKERS_DIR / "geoai_task_worker.py")
    req = json.dumps(
        {
            "action": "evaluate_vector_predictions",
            "params": {
                "pred_path": gpkg,
                "pred_layer": "pred",
                "pred_where": "cls = 'building'",
                "gt_path": gpkg,
                "gt_layer": "gt",
                "iou_threshold": 0.5,
                "compute_hausdorff": True,
            },
        }
    )
    import os

    env = dict(os.environ)
    repo_str = str(REPO_ROOT)
    env["PYTHONPATH"] = (
        repo_str
        if not env.get("PYTHONPATH")
        else repo_str + os.pathsep + env["PYTHONPATH"]
    )
    proc = subprocess.run(
        [sys.executable, "-u", worker_script],
        input=req + "\n",
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=repo_str,
    )
    assert (
        proc.returncode == 0
    ), f"worker failed (rc={proc.returncode}): stdout={proc.stdout} stderr={proc.stderr}"
    messages = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    ok_msgs = [m for m in messages if m.get("type") == "ok"]
    assert len(ok_msgs) == 1
    assert ok_msgs[0]["result"]["report"]["tp"] == 1


def test_vector_worker_rejects_mixed_class_types_and_reports_warnings(
    tmp_path, monkeypatch
):
    """Numeric vs. text classes fail loudly, and library warnings reach the user."""
    messages = []
    monkeypatch.setattr(WORKER, "_emit", messages.append)
    pred_path = str(tmp_path / "pred.gpkg")
    gt_path = str(tmp_path / "gt.gpkg")
    geometry = [box(0, 0, 1, 1), box(5, 5, 6, 6)]
    gpd.GeoDataFrame({"cls": ["1", "2"]}, geometry=geometry, crs="EPSG:4326").to_file(
        pred_path
    )
    gpd.GeoDataFrame({"cls": [1, 2]}, geometry=geometry, crs="EPSG:4326").to_file(
        gt_path
    )
    params = {"pred_path": pred_path, "gt_path": gt_path}

    with pytest.raises(ValueError, match="different types"):
        WORKER._task_evaluate_vector_predictions({**params, "class_col": "cls"})

    report = WORKER._task_evaluate_vector_predictions(params)["report"]
    assert report["tp"] == 2
    assert any("degrees" in m.get("message", "") for m in messages)


def test_raster_worker_handles_fully_ignored_input(tmp_path, monkeypatch):
    """A raster pair without valid pixels still produces a report."""
    monkeypatch.setattr(WORKER, "_emit", lambda _msg: None)
    path = str(tmp_path / "empty.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="uint8",
        crs="EPSG:32648",
        transform=from_origin(0, 40, 10, 10),
        nodata=255,
    ) as dst:
        dst.write(np.full((1, 4, 4), 255, dtype=np.uint8))
    report = WORKER._task_compute_confusion_matrix_report(
        {"ground_truth_path": path, "prediction_path": path}
    )["report"]
    assert sum(report["support"]) == 0
    assert WORKER._fmt_metric(None) == "n/a"
