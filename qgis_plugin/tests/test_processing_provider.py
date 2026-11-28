"""Unit tests for the native QGIS Processing Provider and unified Task Monitor."""

from __future__ import annotations

import configparser
import io
import json
import pathlib
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qgis.PyQt.QtCore import QObject, pyqtSignal
from qgis.PyQt.QtWidgets import QApplication, QMainWindow

from geoai.core import geoai_task_subprocess as gts
from geoai.core import processing_monitor as pm_core
from geoai.core.processing_monitor import ProcessingMonitor, TaskStatus
from geoai.dialogs.processing_monitor import (
    ProcessingMonitorDockWidget,
    cancel_monitored_worker,
    monitor_qthread_worker,
)
from geoai.geoai_plugin import GeoAIPlugin
from geoai.processing import (
    ALL_ALGORITHMS,
    GeoAIExportTrainingTilesAlgorithm,
    GeoAIImageClassificationAlgorithm,
    GeoAIInstanceSegmentationAlgorithm,
    GeoAIMaskToVectorAlgorithm,
    GeoAIObjectDetectionAlgorithm,
    GeoAIProcessingProvider,
    GeoAISemanticSegmentationAlgorithm,
    GeoAIVectorRegularizationAlgorithm,
)
from geoai.processing import algorithms as alg_mod
from geoai.workers import geoai_task_worker, worker_common

PLUGIN_DIR = pathlib.Path(__file__).resolve().parent.parent / "geoai"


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
    """Minimal QgsProcessingFeedback stand-in for headless tests."""

    def __init__(self, cancel_after_calls: int | None = None):
        self._canceled = False
        self._cancel_after_calls = cancel_after_calls
        self._cancel_checks = 0
        self.infos: list[str] = []
        self.progress_values: list[float] = []

    def isCanceled(self) -> bool:
        self._cancel_checks += 1
        if (
            self._cancel_after_calls is not None
            and self._cancel_checks >= self._cancel_after_calls
        ):
            self._canceled = True
        return self._canceled

    def cancel(self) -> None:
        self._canceled = True

    def pushInfo(self, text: str) -> None:
        self.infos.append(text)

    def setProgress(self, value: float) -> None:
        self.progress_values.append(float(value))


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


# ===========================================================================
# 1. Provider metadata, algorithm registration, metadata.txt, plugin lifecycle
# ===========================================================================


def test_provider_metadata_and_all_seven_algorithms():
    provider = GeoAIProcessingProvider()
    assert provider.id() == "geoai"
    assert provider.name() == "GeoAI"
    assert "GeoAI" in provider.longName()
    assert provider.icon() is not None

    provider.loadAlgorithms()
    loaded = provider.algorithms()
    assert len(loaded) == 7
    assert len(ALL_ALGORITHMS) == 7

    names = {alg.name() for alg in loaded}
    expected_names = {
        "semantic_segmentation",
        "object_detection",
        "instance_segmentation",
        "image_classification",
        "regularize_buildings",
        "mask_to_vector",
        "export_training_tiles",
    }
    assert names == expected_names

    for alg in loaded:
        alg.initAlgorithm()
        assert alg.parameterDefinitions()
        assert alg.displayName()
        assert alg.group()
        assert alg.groupId()
        assert alg.shortHelpString()
        clone = alg.createInstance()
        assert type(clone) is type(alg)
        assert clone is not alg


def test_metadata_declares_processing_provider():
    parser = configparser.ConfigParser()
    parser.read(PLUGIN_DIR / "metadata.txt", encoding="utf-8")
    assert parser.get("general", "hasProcessingProvider").strip().lower() == "yes"


def test_plugin_registers_and_unregisters_processing_provider(monkeypatch):
    import qgis.core

    registry = MagicMock()
    monkeypatch.setattr(
        qgis.core.QgsApplication, "processingRegistry", lambda: registry
    )

    iface = _FakeIface()
    plugin = GeoAIPlugin(iface)
    try:
        plugin.initGui()
        assert isinstance(plugin.provider, GeoAIProcessingProvider)
        registry.addProvider.assert_called_once_with(plugin.provider)

        provider_ref = plugin.provider
        plugin.unload()
        registry.removeProvider.assert_called_once_with(provider_ref)
        assert plugin.provider is None
    finally:
        iface.mainWindow().close()


# ===========================================================================
# 2. Algorithm execution, progress streaming, cancellation, worker tasks
# ===========================================================================


def test_semantic_segmentation_algorithm_delegates_and_streams_progress(
    monkeypatch, isolated_monitor
):
    captured = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        captured["action"] = action
        captured["params"] = params
        captured["task_id"] = task_id
        if progress_callback:
            progress_callback("Tile 1/2 (50%)")
            progress_callback("Finishing mosaic 100%")
        return {"output_path": params["output_path"]}

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)

    alg = GeoAISemanticSegmentationAlgorithm()
    alg.initAlgorithm()
    feedback = _FakeFeedback()
    layer = SimpleNamespace(source=lambda: "/tmp/input.tif")
    result = alg.processAlgorithm(
        {
            "INPUT": layer,
            "MODEL_PATH": "/tmp/model.pth",
            "ARCHITECTURE": 3,  # deeplabv3plus
            "ENCODER": "resnet50",
            "NUM_CHANNELS": 4,
            "NUM_CLASSES": 3,
            "WINDOW_SIZE": 256,
            "OVERLAP": 64,
            "BATCH_SIZE": 8,
            "OUTPUT": "/tmp/out_mask.tif",
        },
        context=None,
        feedback=feedback,
    )

    assert result == {"OUTPUT": "/tmp/out_mask.tif"}
    assert captured["action"] == "semantic_segmentation"
    assert captured["params"]["input_path"] == "/tmp/input.tif"
    assert captured["params"]["architecture"] == "deeplabv3plus"
    assert captured["params"]["encoder_name"] == "resnet50"
    assert captured["params"]["num_channels"] == 4
    assert captured["params"]["num_classes"] == 3
    assert "Tile 1/2 (50%)" in feedback.infos
    assert 50.0 in feedback.progress_values
    assert feedback.progress_values[-1] == 100.0

    task = isolated_monitor.get(captured["task_id"])
    assert task is not None
    assert task.status == TaskStatus.COMPLETED


@pytest.mark.parametrize(
    ("alg_cls", "params", "expected_action", "output_key"),
    [
        (
            GeoAIObjectDetectionAlgorithm,
            {
                "INPUT": "/tmp/in.tif",
                "MODEL_PATH": "/tmp/det.pth",
                "CONFIDENCE_THRESHOLD": 0.65,
                "OUTPUT": "/tmp/det.tif",
            },
            "object_detection",
            "OUTPUT",
        ),
        (
            GeoAIInstanceSegmentationAlgorithm,
            {
                "INPUT": "/tmp/in.tif",
                "MODEL_PATH": "/tmp/inst.pth",
                "NMS_THRESHOLD": 0.4,
                "OUTPUT": "/tmp/inst.tif",
            },
            "instance_segmentation",
            "OUTPUT",
        ),
        (
            GeoAIImageClassificationAlgorithm,
            {
                "INPUT": "/tmp/in.tif",
                "MODEL_PATH": "/tmp/cls.ckpt",
                "CHIP_SIZE": 512,
                "OUTPUT": "/tmp/cls.tif",
            },
            "image_classification",
            "OUTPUT",
        ),
        (
            GeoAIVectorRegularizationAlgorithm,
            {
                "INPUT": SimpleNamespace(source=lambda: "/tmp/bld.gpkg|layername=bld"),
                "PARALLEL_THRESHOLD": 1.5,
                "OUTPUT": "/tmp/bld_reg.gpkg",
            },
            "regularize_buildings",
            "OUTPUT",
        ),
        (
            GeoAIMaskToVectorAlgorithm,
            {
                "INPUT": "/tmp/mask.tif",
                "MIN_AREA": 20.0,
                "ORTHOGONALIZE": False,
                "OUTPUT": "/tmp/mask.gpkg",
            },
            "raster_to_vector",
            "OUTPUT",
        ),
        (
            GeoAIMaskToVectorAlgorithm,
            {
                "INPUT": "/tmp/mask.tif",
                "MIN_AREA": 20.0,
                "ORTHOGONALIZE": True,
                "EPSILON": 1.5,
                "OUTPUT": "/tmp/mask_ortho.gpkg",
            },
            "vectorize_mask",
            "OUTPUT",
        ),
        (
            GeoAIExportTrainingTilesAlgorithm,
            {
                "INPUT_RASTER": "/tmp/img.tif",
                "INPUT_LABELS": "/tmp/lbl.gpkg",
                "TILE_SIZE": 512,
                "STRIDE": 256,
                "METADATA_FORMAT": 1,  # COCO
                "OUTPUT_FOLDER": "/tmp/tiles",
            },
            "export_geotiff_tiles",
            "OUTPUT_FOLDER",
        ),
    ],
)
def test_all_algorithms_dispatch_expected_worker_actions(
    monkeypatch, alg_cls, params, expected_action, output_key
):
    seen = {}

    def fake_run(action, task_params, **_kwargs):
        seen["action"] = action
        seen["params"] = task_params
        if output_key == "OUTPUT_FOLDER":
            return {"output_dir": task_params["out_folder"]}
        return {"output_path": task_params["output_path"]}

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    alg = alg_cls()
    alg.initAlgorithm()
    out = alg.processAlgorithm(params, context=None, feedback=_FakeFeedback())

    assert seen["action"] == expected_action
    assert expected_action in geoai_task_worker._TASKS
    assert output_key in out and out[output_key]
    if expected_action == "regularize_buildings":
        assert seen["params"]["input_path"] == "/tmp/bld.gpkg"
    if expected_action == "export_geotiff_tiles":
        assert seen["params"]["metadata_format"] == "COCO"


def test_algorithm_cancellation_propagates_to_subprocess_and_monitor(
    monkeypatch, isolated_monitor
):
    cancel_observed = threading.Event()
    recorded_task_id = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        recorded_task_id["id"] = task_id
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                cancel_observed.set()
                raise RuntimeError("Task cancelled")
            time.sleep(0.02)
        return {"output_path": params["output_path"]}

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    feedback = _FakeFeedback()

    # Cancel from feedback after a brief delay
    def _trigger_cancel():
        time.sleep(0.08)
        feedback.cancel()

    threading.Thread(target=_trigger_cancel, daemon=True).start()

    alg = GeoAIObjectDetectionAlgorithm()
    alg.initAlgorithm()
    out = alg.processAlgorithm(
        {
            "INPUT": "/tmp/in.tif",
            "MODEL_PATH": "/tmp/m.pth",
            "OUTPUT": "/tmp/out.tif",
        },
        context=None,
        feedback=feedback,
    )

    assert cancel_observed.is_set()
    assert out == {}
    task = isolated_monitor.get(recorded_task_id["id"])
    assert task is not None
    assert task.status == TaskStatus.CANCELLED


def test_algorithm_failure_records_monitor_error_and_raises_processing_exception(
    monkeypatch, isolated_monitor
):
    def fake_run(*_args, **_kwargs):
        raise FileNotFoundError("checkpoint missing")

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    alg = GeoAIImageClassificationAlgorithm()
    alg.initAlgorithm()

    with pytest.raises(alg_mod.QgsProcessingException, match="checkpoint missing"):
        alg.processAlgorithm(
            {
                "INPUT": "/tmp/in.tif",
                "MODEL_PATH": "/tmp/missing.ckpt",
                "OUTPUT": "/tmp/out.tif",
            },
            context=None,
            feedback=_FakeFeedback(),
        )

    tasks = isolated_monitor.snapshot()
    assert len(tasks) == 1
    assert tasks[0].status == TaskStatus.FAILED
    assert "Missing or invalid input file" in (tasks[0].error_summary or "")


# ===========================================================================
# 3. Worker VRAM telemetry collection, JSON parsing, and monitor forwarding
# ===========================================================================


def test_collect_worker_metrics_handles_cpu_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    metrics = worker_common.collect_worker_metrics()
    assert metrics["device"] == "CPU"
    assert metrics["vram_allocated_mb"] is None
    assert metrics["vram_reserved_mb"] is None
    assert metrics["vram_total_mb"] is None
    assert "ram_mb" in metrics


def test_collect_worker_metrics_reads_cuda_when_available(monkeypatch):
    mb = 1024 * 1024
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        current_device=lambda: 0,
        get_device_name=lambda _idx: "NVIDIA RTX 4090",
        memory_allocated=lambda _idx: 2048 * mb,
        memory_reserved=lambda _idx: 3072 * mb,
        max_memory_allocated=lambda _idx: 2560 * mb,
        get_device_properties=lambda _idx: SimpleNamespace(total_memory=24576 * mb),
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    metrics = worker_common.collect_worker_metrics()
    assert metrics["device"] == "NVIDIA RTX 4090"
    assert metrics["vram_allocated_mb"] == 2048.0
    assert metrics["vram_reserved_mb"] == 3072.0
    assert metrics["vram_peak_mb"] == 2560.0
    assert metrics["vram_total_mb"] == 24576.0

    buf = io.StringIO()
    payload = worker_common.emit_metrics_event(stream=buf, metrics=metrics)
    assert payload["type"] == "metrics"
    parsed = json.loads(buf.getvalue().strip())
    assert parsed["type"] == "metrics"
    assert parsed["device"] == "NVIDIA RTX 4090"
    assert parsed["vram_allocated_mb"] == 2048.0


def test_run_geoai_task_parses_metrics_events_and_updates_monitor(
    monkeypatch, tmp_path, isolated_monitor
):
    worker_script = tmp_path / "workers" / "geoai_task_worker.py"
    worker_script.parent.mkdir(parents=True)
    worker_script.write_text(
        "import json, sys\n"
        "_ = sys.stdin.readline()\n"
        "print(json.dumps({'type': 'metrics', 'device': 'NVIDIA L4', "
        "'vram_allocated_mb': 512.0, 'vram_reserved_mb': 1024.0, "
        "'vram_peak_mb': 768.0, 'vram_total_mb': 24576.0, 'ram_mb': 420.5}), flush=True)\n"
        "print(json.dumps({'type': 'progress', 'message': 'Halfway 50%'}), flush=True)\n"
        "print(json.dumps({'type': 'ok', 'result': {'done': True}}), flush=True)\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(gts, "venv_exists", lambda: True)
    monkeypatch.setattr(gts, "get_venv_python_path", lambda: sys.executable)
    monkeypatch.setattr(gts, "_get_clean_env_for_venv", lambda: dict())
    monkeypatch.setattr(gts, "_get_subprocess_kwargs", lambda: dict())
    fake_core_file = tmp_path / "core" / "geoai_task_subprocess.py"
    fake_core_file.parent.mkdir(parents=True)
    fake_core_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(gts, "__file__", str(fake_core_file))

    task_id = "metrics-test-1"
    isolated_monitor.submit(task_id, "Telemetry test")
    isolated_monitor.start(task_id)

    seen_metrics = []
    seen_progress = []
    res = gts.run_geoai_task(
        "ping",
        {},
        progress_callback=seen_progress.append,
        metrics_callback=seen_metrics.append,
        task_id=task_id,
    )

    assert res == {"done": True}
    assert seen_progress == ["Halfway 50%"]
    assert len(seen_metrics) == 1
    assert seen_metrics[0]["device"] == "NVIDIA L4"

    task = isolated_monitor.get(task_id)
    assert task.gpu is not None
    assert task.gpu.available is True
    assert task.gpu.device_name == "NVIDIA L4"
    assert task.gpu.source == "worker"
    assert task.gpu.allocated_bytes == 512 * 1024 * 1024
    assert task.gpu.reserved_bytes == 1024 * 1024 * 1024
    assert task.gpu.peak_allocated_bytes == 768 * 1024 * 1024
    assert task.gpu.total_bytes == 24576 * 1024 * 1024
    assert task.gpu.ram_mb == 420.5

    # Completing the task must preserve worker-reported VRAM metrics
    isolated_monitor.complete(task_id)
    assert isolated_monitor.get(task_id).gpu.device_name == "NVIDIA L4"


# ===========================================================================
# 4. Monitor cancellation callbacks and ProcessingMonitorDockWidget UI
# ===========================================================================


def test_monitor_cancel_callback_and_dock_ui(isolated_monitor):
    cancelled_flags = []
    task_id = "cancel-ui-1"
    isolated_monitor.submit(task_id, "Long inference")
    isolated_monitor.register_cancel_callback(
        task_id, lambda: cancelled_flags.append(1)
    )
    isolated_monitor.start(task_id)
    isolated_monitor.update_worker_metrics(
        task_id,
        {
            "device": "NVIDIA A100",
            "vram_allocated_mb": 4096.0,
            "vram_reserved_mb": 6144.0,
            "vram_peak_mb": 5120.0,
            "vram_total_mb": 40960.0,
            "ram_mb": 1024.0,
        },
    )

    dock = ProcessingMonitorDockWidget()
    try:
        dock.refresh()
        assert dock.cancel_button.isEnabled()
        gpu_text = dock.gpu_label.text()
        assert "NVIDIA A100" in gpu_text
        assert "4096.0 MB" in gpu_text
        assert "40960.0 MB" in gpu_text
        assert "Worker RAM: 1024.0 MB" in gpu_text

        dock.cancel_button.click()
        assert cancelled_flags == [1]
        assert isolated_monitor.get(task_id).status == TaskStatus.CANCELLED
        assert not dock.cancel_button.isEnabled()
        assert not isolated_monitor.has_cancel_callback(task_id)
    finally:
        dock.close()


def test_cancel_active_task_picks_latest_running_task(isolated_monitor):
    calls = []
    isolated_monitor.submit("t1", "Task 1")
    isolated_monitor.start("t1")
    isolated_monitor.complete("t1")

    isolated_monitor.submit("t2", "Task 2")
    isolated_monitor.register_cancel_callback("t2", lambda: calls.append("t2"))
    isolated_monitor.start("t2")

    cancelled_id = isolated_monitor.cancel_active_task()
    assert cancelled_id == "t2"
    assert calls == ["t2"]
    assert isolated_monitor.get("t2").status == TaskStatus.CANCELLED
    assert isolated_monitor.cancel_active_task() is None


def test_monitor_qthread_worker_helper_lifecycle_and_cancel(isolated_monitor):
    class FakeWorker(QObject):
        started = pyqtSignal()
        progress = pyqtSignal(str)
        finished = pyqtSignal(str)
        error = pyqtSignal(str)

        def __init__(self):
            super().__init__()
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

        @staticmethod
        def isRunning():
            return False

        @staticmethod
        def isFinished():
            return False

    parent = QObject()
    worker = FakeWorker()
    task_id = monitor_qthread_worker(
        parent,
        worker,
        "Helper test task",
        prefix="helper",
        monitor=isolated_monitor,
    )
    worker.started.emit()
    worker.progress.emit("Step 1")
    assert isolated_monitor.get(task_id).status == TaskStatus.RUNNING
    assert isolated_monitor.is_cancellable(task_id)

    assert isolated_monitor.cancel_task(task_id) is True
    assert worker.cancelled is True
    assert isolated_monitor.get(task_id).status == TaskStatus.CANCELLED

    # Verify cancel_monitored_worker handles already-cancelled tasks cleanly
    cancel_monitored_worker(worker, monitor=isolated_monitor)
    assert isolated_monitor.get(task_id).status == TaskStatus.CANCELLED


# ===========================================================================
# 5. All 7 GeoAI plugin panel dialogs are wired into ProcessingMonitor
# ===========================================================================


def test_worker_new_task_handlers_and_main_emits_metrics(monkeypatch):
    calls = {}
    fake_geoai = SimpleNamespace(
        object_detection=lambda **kw: calls.setdefault("object_detection", kw)
    )
    fake_classify = types.ModuleType("geoai.classify")
    fake_classify.classify_image = lambda **kw: (
        calls.setdefault("classify_image", kw),
        kw["output_path"],
    )[1]
    fake_utils_geom = types.ModuleType("geoai.utils.geometry")
    fake_utils_geom.regularize = lambda **kw: calls.setdefault("regularize", kw)

    monkeypatch.setattr(geoai_task_worker, "_geoai", lambda: fake_geoai)
    monkeypatch.setitem(sys.modules, "geoai.classify", fake_classify)
    monkeypatch.setitem(sys.modules, "geoai.utils.geometry", fake_utils_geom)
    monkeypatch.setattr(geoai_task_worker, "_emit", lambda _msg: None)

    res_det = geoai_task_worker._task_object_detection(
        {"input_path": "a.tif", "output_path": "det.tif", "model_path": "m.pth"}
    )
    assert res_det == {"output_path": "det.tif"}
    assert calls["object_detection"]["input_path"] == "a.tif"

    res_cls = geoai_task_worker._task_image_classification(
        {"image_path": "a.tif", "output_path": "cls.tif", "model_path": "m.ckpt"}
    )
    assert res_cls == {"output_path": "cls.tif"}
    assert calls["classify_image"]["image_path"] == "a.tif"

    res_reg = geoai_task_worker._task_regularize_buildings(
        {"input_path": "b.gpkg", "output_path": "b_reg.gpkg", "parallel_threshold": 1.2}
    )
    assert res_reg == {"output_path": "b_reg.gpkg"}
    assert calls["regularize"]["data"] == "b.gpkg"
    assert calls["regularize"]["parallel_threshold"] == 1.2

    emitted = []
    monkeypatch.setattr(geoai_task_worker, "_emit", emitted.append)
    monkeypatch.setattr(
        sys,
        "stdin",
        SimpleNamespace(
            readline=lambda: json.dumps(
                {
                    "action": "object_detection",
                    "params": {
                        "input_path": "a.tif",
                        "output_path": "det.tif",
                        "model_path": "m.pth",
                    },
                }
            )
        ),
    )
    assert geoai_task_worker.main() == 0
    assert any(m.get("type") == "metrics" for m in emitted)
    assert emitted[-1]["type"] == "ok"


def test_persistent_subprocess_client_forwards_metrics_lines(
    monkeypatch, tmp_path, isolated_monitor
):
    from geoai.core.subprocess_client import PersistentSubprocessClient

    task_id = "persistent-metrics-1"
    isolated_monitor.submit(task_id, "SamGeo inference")
    isolated_monitor.start(task_id)

    client = PersistentSubprocessClient(tmp_path / "dummy_worker.py")
    lines = iter(
        [
            json.dumps({"type": "heartbeat"}),
            json.dumps(
                {
                    "type": "metrics",
                    "device": "NVIDIA RTX 3090",
                    "vram_allocated_mb": 1024.0,
                    "vram_reserved_mb": 2048.0,
                    "vram_total_mb": 24576.0,
                    "ram_mb": 512.0,
                }
            ),
            json.dumps({"type": "ok", "result": {"status": "done"}}),
        ]
    )
    fake_proc = SimpleNamespace(
        poll=lambda: None,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
    )
    client.process = fake_proc
    monkeypatch.setattr(client, "_read_response_line", lambda _t: next(lines))

    result = client._request_locked({"action": "predict"})
    assert result == {"status": "done"}
    task = isolated_monitor.get(task_id)
    assert task.gpu is not None
    assert task.gpu.device_name == "NVIDIA RTX 3090"
    assert task.gpu.allocated_bytes == 1024 * 1024 * 1024
    assert task.gpu.ram_mb == 512.0
    client.process = None


@pytest.mark.parametrize(
    "dialog_filename",
    [
        "change_detection.py",
        "deepforest_panel.py",
        "instance_segmentation.py",
        "moondream.py",
        "samgeo.py",
        "segmentation.py",
        "water_segmentation.py",
    ],
)
def test_all_seven_panels_wire_into_processing_monitor(dialog_filename):
    source = (PLUGIN_DIR / "dialogs" / dialog_filename).read_text(encoding="utf-8")
    assert "get_processing_monitor" in source
    assert "_processing_monitor" in source
    assert (
        "monitor_qthread_worker" in source or "_monitor_worker" in source
    ), f"{dialog_filename} must register workers with ProcessingMonitor"
