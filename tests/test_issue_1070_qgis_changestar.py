"""Regression tests for QGIS ChangeStar support (issue #1070)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = REPO_ROOT / "qgis_plugin" / "geoai" / "workers"


def _load_worker():
    if str(WORKERS_DIR) not in sys.path:
        sys.path.insert(0, str(WORKERS_DIR))
    path = WORKERS_DIR / "geoai_task_worker.py"
    spec = importlib.util.spec_from_file_location("issue_1070_worker", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WORKER = _load_worker()


class FakeChangeStarDetection:
    instances = []

    def __init__(self, model_name):
        self.model_name = model_name
        self.predict_args = None
        self.instances.append(self)

    def predict(self, before_path, after_path, **kwargs):
        self.predict_args = (before_path, after_path, kwargs)
        return {"change_map": object()}


def _params(**overrides):
    params = {
        "before_path": "before.tif",
        "after_path": "after.tif",
        "output_raster": "changes.tif",
        "output_vector": "changes.gpkg",
        "model_name": "s1_s1c1_vitb",
        "threshold": 0.5,
        "tile_size": 1024,
        "overlap": 64,
        "min_area": 25,
    }
    params.update(overrides)
    return params


def test_changestar_task_is_registered():
    assert WORKER._TASKS["detect_changestar"] is WORKER._task_detect_changestar
    assert WORKER._TASKS["detect_changes"] is WORKER._task_detect_changes


def test_changestar_task_passes_options_and_vectorizes(monkeypatch):
    vectorized = []
    change_module = types.ModuleType("geoai.change_detection")
    change_module.ChangeStarDetection = FakeChangeStarDetection
    raster_module = types.ModuleType("geoai.utils.raster")
    raster_module.raster_to_vector = lambda path, **kwargs: vectorized.append(
        (path, kwargs)
    )
    monkeypatch.setitem(sys.modules, "geoai.change_detection", change_module)
    monkeypatch.setitem(sys.modules, "geoai.utils.raster", raster_module)
    monkeypatch.setattr(WORKER, "_progress", lambda message: None)
    FakeChangeStarDetection.instances.clear()

    result = WORKER._task_detect_changestar(_params())

    detector = FakeChangeStarDetection.instances[0]
    assert detector.model_name == "s1_s1c1_vitb"
    assert detector.predict_args == (
        "before.tif",
        "after.tif",
        {
            "output_change": "changes.tif",
            "tile_size": 1024,
            "overlap": 64,
            "threshold": 0.5,
        },
    )
    assert vectorized == [
        ("changes.tif", {"output_path": "changes.gpkg", "min_area": 25})
    ]
    assert result == {
        "output_raster": "changes.tif",
        "output_vector": "changes.gpkg",
    }


def test_panel_and_docs_expose_changestar_license_and_defaults():
    panel = (
        REPO_ROOT / "qgis_plugin" / "geoai" / "dialogs" / "change_detection.py"
    ).read_text(encoding="utf-8")
    docs = (REPO_ROOT / "docs" / "qgis_plugin.md").read_text(encoding="utf-8")

    assert 'addItems(["AnyChange", "ChangeStar"])' in panel
    assert 'addItems(["s1_s1c1_vitb", "s1_s1c1_vitl"])' in panel
    assert "changestar_threshold_spin.setValue(0.5)" in panel
    assert "changestar_tile_size_spin.setValue(1024)" in panel
    assert "changestar_overlap_spin.setValue(64)" in panel
    for text in (panel, docs):
        assert "EVER-Z/Changen2-ChangeStar1x256" in text
        assert "CC BY-NC-SA 4.0" in text
        assert "non-commercial" in text
