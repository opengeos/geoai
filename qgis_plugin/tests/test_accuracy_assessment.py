"""Unit tests for QGIS Accuracy Assessment helpers, Processing algorithms, and panel (#1104)."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qgis.PyQt.QtWidgets import QApplication, QMainWindow

from geoai.core import accuracy_utils
from geoai.core import processing_monitor as pm_core
from geoai.core.processing_monitor import ProcessingMonitor, TaskStatus
from geoai.dialogs import accuracy_assessment as acc_dialog
from geoai.geoai_plugin import GeoAIPlugin
from geoai.processing import (
    ALL_ALGORITHMS,
    GeoAIRasterAccuracyAlgorithm,
    GeoAIVectorAccuracyAlgorithm,
)
from geoai.processing import algorithms as alg_mod


@pytest.fixture(autouse=True)
def isolated_monitor(monkeypatch):
    monitor = ProcessingMonitor()
    monkeypatch.setattr(pm_core, "_monitor", monitor)
    yield monitor


@pytest.fixture(scope="module", autouse=True)
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


class _FakeFeedback:
    def __init__(self):
        self.infos: list[str] = []
        self.progress_values: list[float] = []

    def isCanceled(self) -> bool:
        return False

    def cancel(self) -> None:
        pass

    def pushInfo(self, text: str) -> None:
        self.infos.append(text)

    def setProgress(self, value: float) -> None:
        self.progress_values.append(float(value))


class _FakeField:
    def __init__(self, name: str):
        self._name = name

    def name(self) -> str:
        return self._name


class _FakeCrs:
    """Minimal CRS stand-in compared by its authority ID."""

    def __init__(self, authid: str):
        self._authid = authid

    def __eq__(self, other) -> bool:
        return self._authid == other._authid


class _FakeIface:
    def __init__(self):
        self._main_window = QMainWindow()

    def mainWindow(self):
        return self._main_window

    def addToolBar(self, toolbar):
        self._main_window.addToolBar(toolbar)

    def removePluginMenu(self, _menu, _action):
        pass

    def removeDockWidget(self, dock_widget):
        self._main_window.removeDockWidget(dock_widget)


class _FakeArray:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class _FakeScalar:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


def test_serialize_and_validate_output_paths(tmp_path):
    raw = {
        "cm": _FakeArray([[5, 1], [0, 4]]),
        "oa": _FakeScalar(0.9),
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        1: {"iou": 0.8},
    }
    safe = accuracy_utils.serialize_accuracy_report(raw)
    assert safe["cm"] == [[5, 1], [0, 4]]
    assert safe["oa"] == 0.9
    assert safe["nan_val"] is None
    assert safe["inf_val"] is None
    assert safe["1"] == {"iou": 0.8}

    out_json = tmp_path / "report.json"
    accuracy_utils.write_accuracy_json(raw, str(out_json))
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["nan_val"] is None
    # Reports follow the umask like any other file, and leave no temp file behind
    plain = tmp_path / "plain.txt"
    plain.write_text("x", encoding="utf-8")
    assert out_json.stat().st_mode == plain.stat().st_mode
    assert not list(tmp_path.glob(".geoai_acc_*"))

    in_file = tmp_path / "in.tif"
    in_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite an input"):
        accuracy_utils.validate_output_paths([str(in_file)], [str(in_file)])
    with pytest.raises(ValueError, match="duplicates another output"):
        accuracy_utils.validate_output_paths(
            [str(in_file)], [str(out_json), str(out_json)]
        )


def test_write_raster_and_vector_csv(tmp_path):
    raster_report = {
        "class_names": ["bg", "water"],
        "support": [6, 4],
        "overall_accuracy": 0.9,
        "cohen_kappa": 0.79,
        "mean_iou": 0.82,
        "mean_f1": 0.9,
        "mean_producers_accuracy": 0.88,
        "mean_users_accuracy": 0.92,
        "mean_boundary_f1": 0.75,
        "mean_boundary_iou": 0.61,
        "ece": 0.04,
        "per_class": {
            "bg": {
                "iou": 0.83,
                "f1": 0.91,
                "producers_accuracy": 0.83,
                "users_accuracy": 1.0,
                "boundary_f1": 0.75,
                "boundary_iou": 0.6,
                "support": 6,
            },
            "water": {
                "iou": 0.8,
                "f1": 0.89,
                "producers_accuracy": 1.0,
                "users_accuracy": 0.8,
                "boundary_f1": 0.75,
                "boundary_iou": 0.62,
                "support": 4,
            },
        },
    }
    r_csv = tmp_path / "raster.csv"
    accuracy_utils.write_raster_accuracy_csv(raster_report, str(r_csv))
    with open(r_csv, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert rows[0]["class_name"] == "bg"
    assert rows[2]["scope"] == "summary"
    assert rows[2]["support"] == "10"

    vector_report = {
        "tp": 3,
        "fp": 1,
        "fn": 1,
        "precision": 0.75,
        "recall": 0.75,
        "f1": 0.75,
        "mean_matched_iou": 0.81,
        "over_segmentation_error": 0.1,
        "under_segmentation_error": 0.08,
        "split_count": 0,
        "merge_count": 1,
        "mean_hausdorff_distance": 1.5,
        "median_hausdorff_distance": 1.5,
        "max_hausdorff_distance": 2.0,
        "iou_threshold": 0.5,
        "per_class": {
            "building": {
                "tp": 3,
                "fp": 1,
                "fn": 1,
                "precision": 0.75,
                "recall": 0.75,
                "f1": 0.75,
                "mean_matched_iou": 0.81,
                "over_segmentation_error": 0.1,
                "under_segmentation_error": 0.08,
                "split_count": 0,
                "merge_count": 1,
                "mean_hausdorff_distance": 1.5,
                "median_hausdorff_distance": 1.5,
                "max_hausdorff_distance": 2.0,
            }
        },
    }
    v_csv = tmp_path / "vector.csv"
    accuracy_utils.write_vector_accuracy_csv(vector_report, str(v_csv))
    with open(v_csv, encoding="utf-8", newline="") as handle:
        v_rows = list(csv.DictReader(handle))
    assert len(v_rows) == 2
    assert v_rows[0]["scope"] == "overall"
    assert v_rows[1]["class_name"] == "building"


def test_raster_accuracy_algorithm_validation_and_dispatch(
    monkeypatch, isolated_monitor, tmp_path
):
    assert GeoAIRasterAccuracyAlgorithm in ALL_ALGORITHMS
    alg = GeoAIRasterAccuracyAlgorithm()
    alg.initAlgorithm()
    assert alg.name() == "raster_accuracy_assessment"
    assert alg.groupId() == "accuracy_assessment"

    pred = str(tmp_path / "pred.tif")
    gt = str(tmp_path / "gt.tif")
    out_json = str(tmp_path / "out.json")
    out_csv = str(tmp_path / "out.csv")

    # Validation errors
    with pytest.raises(alg_mod.QgsProcessingException, match="NUM_CLASSES"):
        alg._build_task(
            {
                "PREDICTION": pred,
                "GROUND_TRUTH": gt,
                "NUM_CLASSES": 1,
                "OUTPUT_JSON": out_json,
            },
            None,
        )
    with pytest.raises(alg_mod.QgsProcessingException, match="IGNORE_INDEX"):
        alg._build_task(
            {
                "PREDICTION": pred,
                "GROUND_TRUTH": gt,
                "IGNORE_INDEX": "abc",
                "OUTPUT_JSON": out_json,
            },
            None,
        )
    with pytest.raises(alg_mod.QgsProcessingException, match="CLASS_NAMES"):
        alg._build_task(
            {
                "PREDICTION": pred,
                "GROUND_TRUTH": gt,
                "NUM_CLASSES": 2,
                "CLASS_NAMES": "only_one",
                "OUTPUT_JSON": out_json,
            },
            None,
        )
    with pytest.raises(alg_mod.QgsProcessingException, match="overwrite an input"):
        alg._build_task(
            {"PREDICTION": pred, "GROUND_TRUTH": gt, "OUTPUT_JSON": pred},
            None,
        )

    captured = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        captured["action"] = action
        captured["params"] = params
        captured["task_id"] = task_id
        if progress_callback:
            progress_callback("Computing 50%")
        return {
            "output_json": params["output_json"],
            "output_csv": params["output_csv"],
        }

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    fb = _FakeFeedback()
    res = alg.processAlgorithm(
        {
            "PREDICTION": pred,
            "GROUND_TRUTH": gt,
            "BAND": 2,
            "NUM_CLASSES": 3,
            "CLASS_NAMES": "bg, water, veg",
            "IGNORE_INDEX": "255",
            "BOUNDARY_TOLERANCE": -1,
            "OUTPUT_JSON": out_json,
            "OUTPUT_CSV": out_csv,
        },
        None,
        fb,
    )
    assert res == {"OUTPUT_JSON": out_json, "OUTPUT_CSV": out_csv}
    assert captured["action"] == "compute_confusion_matrix_report"
    assert captured["params"]["class_names"] == ["bg", "water", "veg"]
    assert captured["params"]["ignore_index"] == 255
    assert captured["params"]["boundary_tolerance"] is None
    assert isolated_monitor.get(captured["task_id"]).status == TaskStatus.COMPLETED


def test_vector_accuracy_algorithm_validation_and_dispatch(monkeypatch, tmp_path):
    assert GeoAIVectorAccuracyAlgorithm in ALL_ALGORITHMS
    alg = GeoAIVectorAccuracyAlgorithm()
    alg.initAlgorithm()
    assert alg.name() == "vector_accuracy_assessment"

    pred = f"{tmp_path / 'data.gpkg'}|layername=pred|subset=class=1"
    gt = f"{tmp_path / 'data.gpkg'}|layername=gt"
    out_json = str(tmp_path / "vec.json")
    out_csv = str(tmp_path / "vec.csv")
    out_diag = str(tmp_path / "diag.gpkg")

    with pytest.raises(alg_mod.QgsProcessingException, match="GT_CLASS_FIELD"):
        alg._build_task(
            {
                "PREDICTION": pred,
                "GROUND_TRUTH": gt,
                "GT_CLASS_FIELD": "label",
                "OUTPUT_JSON": out_json,
            },
            None,
        )

    captured = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        captured["action"] = action
        captured["params"] = params
        return {
            "output_json": params["output_json"],
            "output_csv": params["output_csv"],
            "output_diagnostic_vector": params["output_diagnostic_vector"],
        }

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    res = alg.processAlgorithm(
        {
            "PREDICTION": pred,
            "GROUND_TRUTH": gt,
            "IOU_THRESHOLD": 0.6,
            "CLASS_FIELD": "cls",
            "GT_CLASS_FIELD": "gt_cls",
            "COMPUTE_HAUSDORFF": False,
            "OUTPUT_JSON": out_json,
            "OUTPUT_CSV": out_csv,
            "OUTPUT_DIAGNOSTIC": out_diag,
        },
        None,
        _FakeFeedback(),
    )
    assert res == {
        "OUTPUT_JSON": out_json,
        "OUTPUT_CSV": out_csv,
        "OUTPUT_DIAGNOSTIC": out_diag,
    }
    assert captured["action"] == "evaluate_vector_predictions"
    assert captured["params"]["pred_layer"] == "pred"
    assert captured["params"]["pred_where"] == "class=1"
    assert captured["params"]["gt_layer"] == "gt"
    assert captured["params"]["pred_class_col"] == "cls"
    assert captured["params"]["gt_class_col"] == "gt_cls"


def test_accuracy_dock_panel_and_plugin_toggle(monkeypatch, tmp_path):
    gpkg = tmp_path / "layers.gpkg"
    gpkg.write_text("dummy", encoding="utf-8")

    utm = _FakeCrs("EPSG:32648")
    provider = SimpleNamespace(crs=lambda: utm, name=lambda: "ogr")
    vec_pred = SimpleNamespace(
        crs=lambda: utm,
        dataProvider=lambda: provider,
        id=lambda: "vp",
        name=lambda: "Pred Layer",
        source=lambda: f"{gpkg}|layername=pred",
        subsetString=lambda: "",
        fields=lambda: [_FakeField("cls")],
        type=lambda: 0,
    )
    vec_gt = SimpleNamespace(
        crs=lambda: utm,
        dataProvider=lambda: provider,
        id=lambda: "vg",
        name=lambda: "GT Layer",
        source=lambda: f"{gpkg}|layername=gt",
        subsetString=lambda: "",
        fields=lambda: [_FakeField("gt_cls")],
        type=lambda: 0,
    )
    fake_project = SimpleNamespace(
        mapLayers=lambda: {"vp": vec_pred, "vg": vec_gt},
        mapLayer=lambda lid: {"vp": vec_pred, "vg": vec_gt}.get(lid),
        addMapLayer=MagicMock(),
    )
    monkeypatch.setattr(
        acc_dialog, "QgsProject", SimpleNamespace(instance=lambda: fake_project)
    )

    iface = _FakeIface()
    plugin = GeoAIPlugin(iface)
    try:
        plugin.initGui()
        acc_actions = [a for a in plugin.actions if a.text() == "Accuracy Assessment"]
        assert len(acc_actions) == 1

        dock = acc_dialog.AccuracyAssessmentDockWidget(iface, iface.mainWindow())
        assert dock.mode_tabs.count() == 2
        assert dock.pred_vector_combo.count() == 2

        # Different sublayers in the same .gpkg are accepted
        dock.mode_tabs.setCurrentIndex(1)
        dock.pred_vector_combo.setCurrentIndex(0)
        dock.gt_vector_combo.setCurrentIndex(1)
        action, params, _inputs = dock._build_vector_request()
        assert action == "evaluate_vector_predictions"
        assert params["pred_layer"] == "pred"
        assert params["gt_layer"] == "gt"

        # Unsaved edits would be missing from the file the worker reads
        vec_gt.isModified = lambda: True
        with pytest.raises(ValueError, match="unsaved edits"):
            dock._build_vector_request()
        vec_gt.isModified = lambda: False

        # Populate raster & vector report tables
        dock._on_finished(
            "raster",
            {
                "report": {
                    "class_names": ["bg", "water"],
                    "overall_accuracy": 0.9,
                    "cohen_kappa": 0.8,
                    "mean_iou": 0.82,
                    "mean_f1": 0.9,
                    "mean_producers_accuracy": 0.9,
                    "mean_users_accuracy": 0.9,
                    "mean_boundary_f1": 0.75,
                    "ece": 0.05,
                    "confusion_matrix": [[5, 1], [0, 4]],
                    "per_class": {
                        "bg": {"iou": 0.83, "f1": 0.91, "support": 6},
                        "water": {"iou": 0.8, "f1": 0.89, "support": 4},
                    },
                }
            },
        )
        assert dock.per_class_table.rowCount() == 2
        assert dock.cm_table.rowCount() == 2
        assert dock.export_json_btn.isEnabled() is True
        assert dock.export_csv_btn.isEnabled() is True

        # Export JSON & CSV from panel
        j_out = tmp_path / "panel_out.json"
        c_out = tmp_path / "panel_out.csv"
        monkeypatch.setattr(
            acc_dialog.QFileDialog,
            "getSaveFileName",
            lambda *_a, **_kw: (str(j_out), ""),
        )
        dock.export_json()
        assert j_out.exists()
        monkeypatch.setattr(
            acc_dialog.QFileDialog,
            "getSaveFileName",
            lambda *_a, **_kw: (str(c_out), ""),
        )
        dock.export_csv()
        assert c_out.exists()

        # Vector report display clears confusion matrix table
        dock._on_finished(
            "vector",
            {
                "report": {
                    "tp": 2,
                    "fp": 1,
                    "fn": 0,
                    "precision": 0.67,
                    "recall": 1.0,
                    "f1": 0.8,
                    "mean_matched_iou": 0.78,
                    "over_segmentation_error": 0.1,
                    "under_segmentation_error": 0.1,
                    "split_count": 0,
                    "merge_count": 0,
                }
            },
        )
        assert dock.per_class_table.rowCount() == 1
        assert dock.cm_table.rowCount() == 0

        # Toggle via plugin helper (main window must be shown for Qt isVisible)
        plugin._deps_available = True
        plugin._accuracy_assessment_dock = dock
        iface.mainWindow().show()
        dock.show()
        plugin.toggle_accuracy_assessment_dock()
        assert dock.isHidden() is True
        plugin.toggle_accuracy_assessment_dock()
        assert dock.isHidden() is False
        dock.cleanup()
    finally:
        plugin.unload()
        iface.mainWindow().close()


def test_reloading_diagnostic_layer_replaces_the_previous_one(monkeypatch, tmp_path):
    """A rerun to the same file leaves one diagnostic layer in the project."""
    layers = {}

    class _Layer:
        def __init__(self, source, _name, _provider):
            self._source = source
            self._id = f"layer{len(layers)}_{id(self)}"

        def id(self):
            return self._id

        def source(self):
            return self._source

        def fields(self):
            return []

        def isValid(self):
            return True

    project = SimpleNamespace(
        mapLayers=lambda: dict(layers),
        addMapLayer=lambda lyr: layers.__setitem__(lyr.id(), lyr),
        removeMapLayers=lambda ids: [layers.pop(i) for i in ids],
    )
    monkeypatch.setattr(
        acc_dialog, "QgsProject", SimpleNamespace(instance=lambda: project)
    )
    monkeypatch.setattr(acc_dialog, "QgsVectorLayer", _Layer)

    path = str(tmp_path / "diag.gpkg")
    load = acc_dialog.AccuracyAssessmentDockWidget._load_diagnostic_layer
    load(SimpleNamespace(), path)
    first = next(iter(layers))
    load(SimpleNamespace(), path)
    assert len(layers) == 1
    assert first not in layers
    assert next(iter(layers.values())).source() == f"{path}|layername=diag"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"isModified": lambda: True}, "unsaved edits"),
        ({"crs": lambda: _FakeCrs("EPSG:4326")}, "set only in QGIS"),
        (
            {"dataProvider": lambda: SimpleNamespace(name=lambda: "memory")},
            "temporary scratch layer",
        ),
    ],
)
def test_vector_algorithm_rejects_layers_that_differ_from_their_file(
    tmp_path, overrides, message
):
    """Layer state that only exists in QGIS is refused instead of ignored."""

    def _layer(name, **changes):
        utm = _FakeCrs("EPSG:32648")
        attrs = {
            "name": lambda: name,
            "source": lambda: str(tmp_path / f"{name}.gpkg"),
            "crs": lambda: utm,
            "isModified": lambda: False,
            "dataProvider": lambda: SimpleNamespace(
                name=lambda: "ogr", crs=lambda: utm
            ),
        }
        return SimpleNamespace(**{**attrs, **changes})

    alg = GeoAIVectorAccuracyAlgorithm()
    alg.initAlgorithm()
    params = {
        "PREDICTION": _layer("pred"),
        "GROUND_TRUTH": _layer("gt"),
        "OUTPUT_JSON": str(tmp_path / "out.json"),
    }
    alg._build_task(params, None)
    params["GROUND_TRUTH"] = _layer("gt", **overrides)
    with pytest.raises(alg_mod.QgsProcessingException, match=message):
        alg._build_task(params, None)


def test_parse_layer_uri_keeps_numeric_sublayer_ids():
    """``layerid=`` sources select that sublayer instead of the first one."""
    assert alg_mod._parse_layer_uri("a.gpkg|layerid=1") == ("a.gpkg", 1, None)
    assert alg_mod._parse_layer_uri("a.gpkg|layername=x") == ("a.gpkg", "x", None)


def test_csv_labels_are_not_spreadsheet_formulas(tmp_path):
    """Formula-like class labels are quoted, while negative numbers are not."""
    out = tmp_path / "v.csv"
    accuracy_utils.write_vector_accuracy_csv(
        {"per_class": {"=1+1": {"tp": 1}, "-1": {"tp": 2}}}, str(out)
    )
    accuracy_utils.write_raster_accuracy_csv(
        {"class_names": ["@cmd"], "per_class": {"@cmd": {"support": 3}}},
        str(tmp_path / "r.csv"),
    )
    with open(out, encoding="utf-8", newline="") as handle:
        names = [row["class_name"] for row in csv.DictReader(handle)]
    assert names == ["ALL", "-1", "'=1+1"]
    with open(tmp_path / "r.csv", encoding="utf-8", newline="") as handle:
        assert next(csv.DictReader(handle))["class_name"] == "'@cmd"
