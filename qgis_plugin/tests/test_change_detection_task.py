import os
import sys
import types

import pytest

from geoai.workers import geoai_task_worker


@pytest.fixture(autouse=True)
def torch_home(monkeypatch, tmp_path):
    """Keep the SAM checkpoint folder the task creates inside tmp_path."""
    path = tmp_path / "torch_checkpoints"
    monkeypatch.setenv("TORCH_HOME", str(path))
    return path


class FakeChangeDetection:
    instances = []

    def __init__(self, sam_model_type):
        self.sam_model_type = sam_model_type
        self.hyperparameters = None
        self.detect_args = None
        FakeChangeDetection.instances.append(self)

    def set_hyperparameters(self, **kwargs):
        self.hyperparameters = kwargs

    def detect_changes(self, image1_path, image2_path, **kwargs):
        self.detect_args = (image1_path, image2_path, kwargs)


def _install_fakes(monkeypatch, vectorized):
    change_module = types.ModuleType("geoai.change_detection")
    change_module.ChangeDetection = FakeChangeDetection
    raster_module = types.ModuleType("geoai.utils.raster")
    raster_module.raster_to_vector = lambda path, **kwargs: vectorized.append(
        (path, kwargs)
    )
    monkeypatch.setitem(sys.modules, "geoai.change_detection", change_module)
    monkeypatch.setitem(sys.modules, "geoai.utils.raster", raster_module)
    monkeypatch.setattr(geoai_task_worker, "_emit", lambda message: None)
    FakeChangeDetection.instances.clear()


def _params(**overrides):
    params = {
        "before_path": "before.tif",
        "after_path": "after.tif",
        "output_raster": "changes.tif",
        "output_vector": "",
        "sam_model_type": "vit_b",
        "change_confidence_threshold": 150,
        "auto_threshold": False,
        "min_area": 0,
    }
    params.update(overrides)
    return params


def test_detect_changes_is_registered():
    assert (
        geoai_task_worker._TASKS["detect_changes"]
        is geoai_task_worker._task_detect_changes
    )


def test_detect_changes_passes_settings_to_anychange(monkeypatch):
    vectorized = []
    _install_fakes(monkeypatch, vectorized)

    result = geoai_task_worker._task_detect_changes(_params())

    detector = FakeChangeDetection.instances[0]
    assert detector.sam_model_type == "vit_b"
    assert detector.hyperparameters == {
        "change_confidence_threshold": 150,
        "auto_threshold": False,
    }
    assert detector.detect_args == (
        "before.tif",
        "after.tif",
        {
            "output_path": "changes.tif",
            "return_results": False,
            "export_instance_masks": False,
            "instance_masks_output_path": None,
        },
    )
    assert vectorized == []
    assert result == {"output_raster": "changes.tif", "output_vector": ""}


def test_detect_changes_vectorizes_when_requested(monkeypatch):
    vectorized = []
    _install_fakes(monkeypatch, vectorized)

    result = geoai_task_worker._task_detect_changes(
        _params(output_vector="changes.gpkg", min_area=50)
    )

    detect_kwargs = FakeChangeDetection.instances[0].detect_args[2]
    instance_raster = detect_kwargs["instance_masks_output_path"]
    assert detect_kwargs["export_instance_masks"] is True
    assert os.path.basename(instance_raster) == "instances.tif"
    assert vectorized == [
        (instance_raster, {"output_path": "changes.gpkg", "min_area": 50})
    ]
    assert not os.path.exists(os.path.dirname(instance_raster))
    assert result["output_vector"] == "changes.gpkg"


def test_detect_changes_keeps_user_files_next_to_outputs(monkeypatch, tmp_path):
    _install_fakes(monkeypatch, [])
    user_file = tmp_path / "changes_instances.tif"
    user_file.write_bytes(b"keep")

    geoai_task_worker._task_detect_changes(
        _params(
            output_raster=str(tmp_path / "changes.tif"),
            output_vector=str(tmp_path / "changes.gpkg"),
        )
    )

    assert user_file.read_bytes() == b"keep"


def test_detect_changes_cleans_up_when_vectorization_fails(monkeypatch):
    _install_fakes(monkeypatch, [])
    instance_rasters = []

    def failing_raster_to_vector(path, **kwargs):
        instance_rasters.append(path)
        raise RuntimeError("vectorization failed")

    monkeypatch.setattr(
        sys.modules["geoai.utils.raster"], "raster_to_vector", failing_raster_to_vector
    )

    with pytest.raises(RuntimeError, match="vectorization failed"):
        geoai_task_worker._task_detect_changes(_params(output_vector="changes.gpkg"))

    assert not os.path.exists(os.path.dirname(instance_rasters[0]))


def test_detect_changes_creates_missing_folders(monkeypatch, tmp_path, torch_home):
    _install_fakes(monkeypatch, [])
    output_raster = tmp_path / "new" / "changes.tif"
    output_vector = tmp_path / "other" / "changes.gpkg"

    geoai_task_worker._task_detect_changes(
        _params(output_raster=str(output_raster), output_vector=str(output_vector))
    )

    assert torch_home.is_dir()
    assert output_raster.parent.is_dir()
    assert output_vector.parent.is_dir()


class FakeChangeStarDetection:
    instances = []

    def __init__(self, model_name):
        self.model_name = model_name
        self.predict_args = None
        FakeChangeStarDetection.instances.append(self)

    def predict(self, image1_path, image2_path, **kwargs):
        self.predict_args = (image1_path, image2_path, kwargs)
        return {"change_map": object()}


def _install_changestar_fakes(monkeypatch, vectorized):
    change_module = types.ModuleType("geoai.change_detection")
    change_module.ChangeStarDetection = FakeChangeStarDetection
    raster_module = types.ModuleType("geoai.utils.raster")
    raster_module.raster_to_vector = lambda path, **kwargs: vectorized.append(
        (path, kwargs)
    )
    monkeypatch.setitem(sys.modules, "geoai.change_detection", change_module)
    monkeypatch.setitem(sys.modules, "geoai.utils.raster", raster_module)
    monkeypatch.setattr(geoai_task_worker, "_emit", lambda message: None)
    FakeChangeStarDetection.instances.clear()


def _changestar_params(**overrides):
    params = {
        "before_path": "before.tif",
        "after_path": "after.tif",
        "output_raster": "changes.tif",
        "output_vector": "",
        "model_name": "s1_s1c1_vitb",
        "threshold": 0.5,
        "tile_size": 1024,
        "overlap": 64,
        "min_area": 0,
    }
    params.update(overrides)
    return params


def test_detect_changestar_is_registered():
    assert (
        geoai_task_worker._TASKS["detect_changestar"]
        is geoai_task_worker._task_detect_changestar
    )


def test_detect_changestar_skips_vectorization_when_empty(monkeypatch, tmp_path):
    vectorized = []
    _install_changestar_fakes(monkeypatch, vectorized)
    output_raster = tmp_path / "out" / "changes.tif"

    result = geoai_task_worker._task_detect_changestar(
        _changestar_params(output_raster=str(output_raster), output_vector="")
    )

    detector = FakeChangeStarDetection.instances[0]
    assert detector.model_name == "s1_s1c1_vitb"
    assert detector.predict_args == (
        "before.tif",
        "after.tif",
        {
            "output_change": str(output_raster),
            "tile_size": 1024,
            "overlap": 64,
            "threshold": 0.5,
        },
    )
    assert output_raster.parent.is_dir()
    assert vectorized == []
    assert result == {"output_raster": str(output_raster), "output_vector": ""}


def test_change_detection_worker_dispatches_by_method(monkeypatch):
    from geoai.core import geoai_task_subprocess
    from geoai.dialogs.change_detection import ChangeDetectionWorker

    calls = []

    def fake_run_geoai_task(action, params, **kwargs):
        calls.append((action, params))
        return {"output_raster": params["output_raster"], "output_vector": ""}

    monkeypatch.setattr(geoai_task_subprocess, "run_geoai_task", fake_run_geoai_task)

    for method, expected_action in [
        ("AnyChange", "detect_changes"),
        ("ChangeStar", "detect_changestar"),
    ]:
        worker = ChangeDetectionWorker(
            {
                "method": method,
                "before_path": "before.tif",
                "after_path": "after.tif",
                "output_raster": "changes.tif",
                "output_vector": "",
            }
        )
        worker.run()

    assert [c[0] for c in calls] == ["detect_changes", "detect_changestar"]
    assert all("method" not in c[1] for c in calls)


def test_panel_method_toggle_and_overlap_validation_before_overwrite_prompt(
    monkeypatch, tmp_path
):
    from unittest.mock import MagicMock

    from PyQt6.QtWidgets import QApplication, QMessageBox

    from geoai.dialogs import change_detection as cd_mod

    app = QApplication.instance() or QApplication([])
    assert app is not None

    monkeypatch.setattr(
        cd_mod,
        "QgsProject",
        types.SimpleNamespace(
            instance=lambda: types.SimpleNamespace(mapLayers=lambda: {})
        ),
    )
    dock = cd_mod.ChangeDetectionDockWidget(iface=None)
    try:
        assert dock.method_combo.currentText() == "AnyChange"
        assert not dock.anychange_settings.isHidden()
        assert dock.changestar_settings.isHidden()

        dock.method_combo.setCurrentText("ChangeStar")
        assert dock.anychange_settings.isHidden()
        assert not dock.changestar_settings.isHidden()

        existing_out = tmp_path / "existing.tif"
        existing_out.write_bytes(b"old")
        dock.output_raster_edit.setText(str(existing_out))
        dock.changestar_tile_size_spin.setValue(512)
        dock.changestar_overlap_spin.setValue(512)

        overlap_rect = MagicMock()
        overlap_rect.width.return_value = 256.0
        overlap_rect.height.return_value = 256.0
        before_layer = MagicMock()
        before_layer.extent.return_value.intersect.return_value = overlap_rect
        before_layer.rasterUnitsPerPixelX.return_value = 1.0
        before_layer.rasterUnitsPerPixelY.return_value = 1.0
        before_layer.source.return_value = str(tmp_path / "before.tif")
        after_layer = MagicMock()
        after_layer.source.return_value = str(tmp_path / "after.tif")
        monkeypatch.setattr(
            dock, "_selected_layers", lambda: (before_layer, after_layer)
        )

        prompted = []
        errors = []
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *args, **kwargs: prompted.append(args)
            or QMessageBox.StandardButton.Yes,
        )
        monkeypatch.setattr(dock, "show_error", lambda msg: errors.append(msg))

        dock.run_detection()

        assert prompted == []
        assert errors == ["ChangeStar overlap must be smaller than tile size."]

        errors.clear()
        dock.changestar_tile_size_spin.setValue(513)
        dock.changestar_overlap_spin.setValue(64)
        dock.run_detection()

        assert prompted == []
        assert errors == ["ChangeStar tile size must be a multiple of 16."]
    finally:
        dock.cleanup()
        dock.deleteLater()
