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
from qgis.PyQt.QtCore import QObject, QThread, pyqtSignal
from qgis.PyQt.QtWidgets import QApplication, QMainWindow

from geoai.core import geoai_task_subprocess as gts
from geoai.core import processing_monitor as pm_core
from geoai.core.processing_monitor import (
    GPUMetrics,
    ProcessingMonitor,
    TaskStatus,
    get_current_task_id,
    task_context,
)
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
    GeoAIPansharpenAlgorithm,
    GeoAIPansharpenEvalAlgorithm,
    GeoAIProcessingProvider,
    GeoAIRasterAccuracyAlgorithm,
    GeoAISARFloodDetectionAlgorithm,
    GeoAISARIndicesAlgorithm,
    GeoAISARSpeckleFilterAlgorithm,
    GeoAISemanticSegmentationAlgorithm,
    GeoAITemporalGapFillAlgorithm,
    GeoAIVectorAccuracyAlgorithm,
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
    assert provider.supportsNonFileBasedOutput() is False

    provider.loadAlgorithms()
    loaded = provider.algorithms()
    assert len(loaded) == 15
    assert len(ALL_ALGORITHMS) == 15

    names = {alg.name() for alg in loaded}
    expected_names = {
        "semantic_segmentation",
        "object_detection",
        "instance_segmentation",
        "image_classification",
        "regularize_buildings",
        "mask_to_vector",
        "export_training_tiles",
        "raster_accuracy_assessment",
        "vector_accuracy_assessment",
        "sar_speckle_filter",
        "sar_indices",
        "sar_flood_detection",
        "temporal_gap_fill",
        "pansharpen",
        "evaluate_pansharpening",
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
        qgis.core.QgsApplication,
        "processingRegistry",
        lambda: registry,
        raising=False,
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
        assert seen["params"]["layer"] == "bld"
    if expected_action == "export_geotiff_tiles":
        assert seen["params"]["metadata_format"] == "COCO"


def test_algorithm_cancellation_propagates_to_subprocess_and_monitor(
    monkeypatch, isolated_monitor
):
    worker_started = threading.Event()
    cancel_observed = threading.Event()
    recorded_task_id = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        recorded_task_id["id"] = task_id
        worker_started.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                cancel_observed.set()
                raise gts.TaskCancelledError("Task cancelled")
            time.sleep(0.02)
        return {"output_path": params["output_path"]}

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    feedback = _FakeFeedback()

    # Wait until fake_run has started before cancelling feedback.
    def _trigger_cancel():
        if worker_started.wait(timeout=2.0):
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
    assert (
        isolated_monitor.register_cancel_callback(
            task_id, lambda: cancelled_flags.append(1)
        )
        is True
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
        assert isolated_monitor.register_cancel_callback(task_id, lambda: None) is False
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

    task_a = "persistent-metrics-a"
    task_b = "persistent-metrics-b"
    isolated_monitor.submit(task_a, "DeepForest inference")
    isolated_monitor.start(task_a)
    isolated_monitor.submit(task_b, "Moondream inference")
    isolated_monitor.start(task_b)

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

    # Passing task_a explicitly attributes telemetry to task A, not task B.
    result = client._request_locked({"action": "predict"}, task_id=task_a)
    assert result == {"status": "done"}
    assert isolated_monitor.get(task_a).gpu.device_name == "NVIDIA RTX 3090"
    assert isolated_monitor.get(task_a).gpu.allocated_bytes == 1024 * 1024 * 1024
    assert isolated_monitor.get(task_a).gpu.ram_mb == 512.0
    assert (
        isolated_monitor.get(task_b).gpu is None
        or isolated_monitor.get(task_b).gpu.source != "worker"
    )

    # Unbound telemetry (no task_id and no thread task_context) must not touch task B.
    isolated_monitor.update_worker_metrics(
        None, {"device": "NVIDIA A10", "vram_allocated_mb": 999.0}
    )
    assert (
        isolated_monitor.get(task_b).gpu is None
        or isolated_monitor.get(task_b).gpu.source != "worker"
    )

    # Binding task_b via task_context attributes metrics without explicit task_id.
    lines_b = iter(
        [
            json.dumps(
                {
                    "type": "metrics",
                    "device": "NVIDIA L40",
                    "vram_allocated_mb": 2048.0,
                }
            ),
            json.dumps({"type": "ok", "result": {"status": "done_b"}}),
        ]
    )
    monkeypatch.setattr(client, "_read_response_line", lambda _t: next(lines_b))
    with task_context(task_b):
        result_b = client._request_locked({"action": "predict"})
    assert result_b == {"status": "done_b"}
    assert isolated_monitor.get(task_b).gpu.device_name == "NVIDIA L40"
    assert isolated_monitor.get(task_a).gpu.device_name == "NVIDIA RTX 3090"
    client.process = None


def test_worker_metrics_do_not_merge_local_gpu_peak(isolated_monitor):
    task_id = "local-vs-worker-peak"
    task = isolated_monitor.submit(task_id, "Peak isolation test")
    isolated_monitor.start(task_id)
    # Simulate a 2 GiB local QGIS GPU peak before any worker event arrives.
    task.gpu = GPUMetrics(
        available=True,
        device_name="Local GPU",
        allocated_bytes=512 * 1024 * 1024,
        peak_allocated_bytes=2048 * 1024 * 1024,
        source="local",
    )

    isolated_monitor.update_worker_metrics(
        task_id,
        {
            "device": "NVIDIA L4",
            "vram_allocated_mb": 768.0,
            "vram_peak_mb": 1024.0,
        },
    )
    assert isolated_monitor.get(task_id).gpu.source == "worker"
    assert isolated_monitor.get(task_id).gpu.peak_allocated_bytes == 1024 * 1024 * 1024

    # Subsequent worker events retain the maximum peak across worker events.
    isolated_monitor.update_worker_metrics(
        task_id,
        {
            "device": "NVIDIA L4",
            "vram_allocated_mb": 512.0,
            "vram_peak_mb": 640.0,
        },
    )
    assert isolated_monitor.get(task_id).gpu.peak_allocated_bytes == 1024 * 1024 * 1024


def test_algorithm_format_outputs_error_marks_monitor_failed(
    monkeypatch, isolated_monitor
):
    monkeypatch.setattr(alg_mod, "run_geoai_task", lambda *_a, **_kw: {"ok": True})
    alg = GeoAISemanticSegmentationAlgorithm()
    alg.initAlgorithm()
    monkeypatch.setattr(
        alg,
        "_format_outputs",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("missing output file")),
    )

    with pytest.raises(alg_mod.QgsProcessingException, match="missing output file"):
        alg.processAlgorithm(
            {
                "INPUT": "/tmp/in.tif",
                "MODEL_PATH": "/tmp/m.pth",
                "OUTPUT": "/tmp/out.tif",
            },
            context=None,
            feedback=_FakeFeedback(),
        )

    tasks = isolated_monitor.snapshot()
    assert len(tasks) == 1
    assert tasks[0].status == TaskStatus.FAILED


def test_algorithm_does_not_launch_worker_if_cancelled_before_callback_registered(
    monkeypatch, isolated_monitor
):
    launched = []
    monkeypatch.setattr(
        alg_mod, "run_geoai_task", lambda *a, **kw: launched.append((a, kw))
    )

    orig_submit = isolated_monitor.submit

    def submit_and_cancel_immediately(task_id, name):
        task = orig_submit(task_id, name)
        isolated_monitor.cancel_task(task_id)
        return task

    monkeypatch.setattr(isolated_monitor, "submit", submit_and_cancel_immediately)

    alg = GeoAIObjectDetectionAlgorithm()
    alg.initAlgorithm()
    out = alg.processAlgorithm(
        {
            "INPUT": "/tmp/in.tif",
            "MODEL_PATH": "/tmp/m.pth",
            "OUTPUT": "/tmp/out.tif",
        },
        context=None,
        feedback=_FakeFeedback(),
    )

    assert out == {}
    assert launched == []


def test_image_classification_validates_overlap_against_chip_size(monkeypatch):
    launched = []
    monkeypatch.setattr(
        alg_mod,
        "run_geoai_task",
        lambda action, params, **_kw: (
            launched.append((action, params)),
            {"output_path": params["output_path"]},
        )[1],
    )
    alg = GeoAIImageClassificationAlgorithm()
    alg.initAlgorithm()

    with pytest.raises(alg_mod.QgsProcessingException, match="OVERLAP"):
        alg.processAlgorithm(
            {
                "INPUT": "/tmp/in.tif",
                "MODEL_PATH": "/tmp/cls.ckpt",
                "CHIP_SIZE": 128,
                "OVERLAP": 256,
                "OUTPUT": "/tmp/cls.tif",
            },
            context=None,
            feedback=_FakeFeedback(),
        )
    assert launched == []

    out = alg.processAlgorithm(
        {
            "INPUT": "/tmp/in.tif",
            "MODEL_PATH": "/tmp/cls.ckpt",
            "CHIP_SIZE": 128,
            "OVERLAP": 64,
            "OUTPUT": "/tmp/cls.tif",
        },
        context=None,
        feedback=_FakeFeedback(),
    )
    assert out == {"OUTPUT": "/tmp/cls.tif"}
    assert len(launched) == 1


def test_regularize_buildings_worker_reads_selected_gpkg_layer(monkeypatch):
    calls = {}
    fake_gdf = object()
    fake_gpd = types.ModuleType("geopandas")
    fake_gpd.read_file = lambda path, layer=None: (
        calls.setdefault("read_file", (path, layer)),
        fake_gdf,
    )[1]
    fake_utils_geom = types.ModuleType("geoai.utils.geometry")
    fake_utils_geom.regularize = lambda **kw: calls.setdefault("regularize", kw)

    monkeypatch.setitem(sys.modules, "geopandas", fake_gpd)
    monkeypatch.setitem(sys.modules, "geoai.utils.geometry", fake_utils_geom)
    monkeypatch.setattr(geoai_task_worker, "_emit", lambda _msg: None)

    res = geoai_task_worker._task_regularize_buildings(
        {
            "input_path": "/tmp/features.gpkg",
            "layer": "buildings",
            "output_path": "/tmp/out.gpkg",
            "parallel_threshold": 1.0,
        }
    )
    assert res == {"output_path": "/tmp/out.gpkg"}
    assert calls["read_file"] == ("/tmp/features.gpkg", "buildings")
    assert calls["regularize"]["data"] is fake_gdf
    assert "layer" not in calls["regularize"]


def test_qthread_monitor_binds_task_context_and_runs_on_cancelled(isolated_monitor):
    observed_context_ids = []
    restored = []

    class CancellableWorker(QThread):
        finished = pyqtSignal(str)
        error = pyqtSignal(str)
        progress = pyqtSignal(str)

        def __init__(self):
            super().__init__()
            self._cancel_event = threading.Event()
            self.started_running = threading.Event()

        def cancel(self):
            self._cancel_event.set()

        def run(self):
            observed_context_ids.append(get_current_task_id())
            self.started_running.set()
            self._cancel_event.wait(timeout=2.0)
            if not self._cancel_event.is_set():
                self.finished.emit("done")

    parent = QObject()
    worker = CancellableWorker()
    task_id = monitor_qthread_worker(
        parent,
        worker,
        "Cancellable QThread task",
        prefix="qthread-test",
        monitor=isolated_monitor,
        on_cancelled=lambda: restored.append(True),
    )

    worker.start()
    assert worker.started_running.wait(timeout=2.0)
    assert observed_context_ids == [task_id]

    assert isolated_monitor.cancel_task(task_id) is True
    assert worker.wait(2000)
    for _ in range(50):
        QApplication.processEvents()
        if restored:
            break

    assert restored == [True]
    assert isolated_monitor.get(task_id).status == TaskStatus.CANCELLED
    worker.deleteLater()


def test_cancel_monitored_worker_force_reconciles_aborted_exited_thread(
    isolated_monitor,
):
    task_active = "aborted-active"
    isolated_monitor.submit(task_active, "Aborted loader")
    isolated_monitor.start(task_active)

    class AlreadyExitedWorker:
        _processing_monitor_task_id = task_active

        @staticmethod
        def isRunning():
            return False

        @staticmethod
        def isFinished():
            return True

    cancel_monitored_worker(
        AlreadyExitedWorker(),
        was_running=False,
        monitor=isolated_monitor,
        force=True,
    )
    assert isolated_monitor.get(task_active).status == TaskStatus.CANCELLED

    # Force must still preserve tasks that already reached COMPLETED.
    task_done = "already-completed"
    isolated_monitor.submit(task_done, "Completed loader")
    isolated_monitor.start(task_done)
    isolated_monitor.complete(task_done)

    done_worker = SimpleNamespace(
        _processing_monitor_task_id=task_done,
        isRunning=lambda: False,
        isFinished=lambda: True,
    )
    cancel_monitored_worker(
        done_worker,
        was_running=False,
        monitor=isolated_monitor,
        force=True,
    )
    assert isolated_monitor.get(task_done).status == TaskStatus.COMPLETED


def test_samgeo_tiled_vector_save_cancels_vectorization_without_aborting_sam(
    monkeypatch,
):
    from geoai.dialogs.samgeo import SamGeoDockWidget

    sam_abort_calls = []
    captured_cancel_cb = {}
    captured_vector_cancel_event = {}

    class DummyPanel:
        _save_busy = False
        _tiled_result = {
            "raster": "/tmp/tiled.tif",
            "unique": True,
            "source": "/tmp/a.tif",
        }
        _last_prompt = "building"
        _pending_deletes = []
        sam = SimpleNamespace(abort=lambda: sam_abort_calls.append(1))
        output_format_combo = SimpleNamespace(currentText=lambda: "GeoPackage (*.gpkg)")
        unique_check = SimpleNamespace(isChecked=lambda: True)
        add_to_map_check = SimpleNamespace(isChecked=lambda: False)
        vector_mode_combo = SimpleNamespace(currentIndex=lambda: 0)
        min_area_spin = SimpleNamespace(value=lambda: 10.0)
        smooth_iterations_spin = SimpleNamespace(value=lambda: 3)
        epsilon_spin = SimpleNamespace(value=lambda: 2.0)
        save_btn = SimpleNamespace(setEnabled=lambda _v: None)
        progress_bar = SimpleNamespace(
            setVisible=lambda _v: None, setRange=lambda _a, _b: None
        )
        results_text = SimpleNamespace(append=lambda _t: None)

        @staticmethod
        def _source_image_path():
            return "/tmp/a.tif"

        @staticmethod
        def _resolve_output_path(_ext, _src):
            return "/tmp/out.gpkg", "out"

        @staticmethod
        def _vectorize_mask_raster(_raster, _out, _settings, cancel_event=None):
            captured_vector_cancel_event["event"] = cancel_event

        _dispatch_with_progress = SamGeoDockWidget._dispatch_with_progress

        @staticmethod
        def _run_with_progress(
            work,
            _done,
            _error,
            *,
            cancel_callback=None,
            on_cancelled=None,
            task_name="",
        ):
            captured_cancel_cb["cb"] = cancel_callback
            captured_cancel_cb["on_cancelled"] = on_cancelled
            work()
            return True

        def _end_save(self):
            self._save_busy = False

        @staticmethod
        def log_message(*_a, **_kw):
            pass

    panel = DummyPanel()
    SamGeoDockWidget._save_results(panel, auto=False)

    assert captured_cancel_cb["cb"] is not None
    assert captured_vector_cancel_event["event"] is not None
    assert not captured_vector_cancel_event["event"].is_set()

    # Invoking the save cancel callback sets the vectorization cancel event
    # without aborting the loaded SamGeo model client.
    captured_cancel_cb["cb"]()
    assert captured_vector_cancel_event["event"].is_set()
    assert sam_abort_calls == []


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


def test_worker_error_with_cancelled_in_path_is_not_misclassified(
    monkeypatch, isolated_monitor
):
    monkeypatch.setattr(
        alg_mod,
        "run_geoai_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            FileNotFoundError("No such file: /data/cancelled/image.tif")
        ),
    )
    alg = GeoAISemanticSegmentationAlgorithm()
    alg.initAlgorithm()

    with pytest.raises(alg_mod.QgsProcessingException, match="cancelled/image.tif"):
        alg.processAlgorithm(
            {
                "INPUT": "/data/cancelled/image.tif",
                "MODEL_PATH": "/tmp/m.pth",
                "OUTPUT": "/tmp/out.tif",
            },
            context=None,
            feedback=_FakeFeedback(),
        )

    tasks = isolated_monitor.snapshot()
    assert len(tasks) == 1
    assert tasks[0].status == TaskStatus.FAILED


def test_metrics_callback_mutation_does_not_corrupt_monitor_metrics(isolated_monitor):
    task_id = "isolated-metrics-dict"
    isolated_monitor.submit(task_id, "Metrics isolation")
    isolated_monitor.start(task_id)

    def mutating_cb(payload):
        payload.pop("vram_allocated_mb", None)
        payload["device"] = "CORRUPTED"
        raise RuntimeError("display bug")

    gts._forward_worker_metrics(
        {"device": "NVIDIA L4", "vram_allocated_mb": 1024.0},
        task_id=task_id,
        metrics_callback=mutating_cb,
    )
    task = isolated_monitor.get(task_id)
    assert task.gpu is not None
    assert task.gpu.device_name == "NVIDIA L4"
    assert task.gpu.allocated_bytes == 1024 * 1024 * 1024


def test_subprocess_client_binds_task_id_before_request_inflight_change(
    monkeypatch, tmp_path, isolated_monitor
):
    from geoai.core.subprocess_client import PersistentSubprocessClient

    isolated_monitor.submit("task-a", "A")
    isolated_monitor.start("task-a")
    isolated_monitor.submit("task-b", "B")
    isolated_monitor.start("task-b")

    client = PersistentSubprocessClient(tmp_path / "dummy_worker.py")
    client.set_monitor_task_id("task-a")
    fake_proc = SimpleNamespace(
        poll=lambda: None,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
    )
    client.process = fake_proc

    responses = [
        json.dumps(
            {
                "type": "metrics",
                "device": "NVIDIA RTX 4090",
                "vram_allocated_mb": 512.0,
            }
        ),
        json.dumps({"type": "ok", "result": {"ok": True}}),
    ]
    call_idx = {"i": 0}

    def fake_read(_timeout):
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 0:
            # Simulate another thread rebinding client for subsequent requests
            # while task-a's request is already in flight.
            client.set_monitor_task_id("task-b")
        return responses[idx]

    monkeypatch.setattr(client, "_read_response_line", fake_read)
    assert client._request_locked({"action": "predict"}) == {"ok": True}
    assert isolated_monitor.get("task-a").gpu.device_name == "NVIDIA RTX 4090"
    assert (
        isolated_monitor.get("task-b").gpu is None
        or isolated_monitor.get("task-b").gpu.source != "worker"
    )
    client.process = None


def test_plugin_init_processing_ignores_rejected_provider(monkeypatch):
    import qgis.core

    registry = MagicMock()
    registry.addProvider.return_value = False
    monkeypatch.setattr(
        qgis.core.QgsApplication,
        "processingRegistry",
        lambda: registry,
        raising=False,
    )

    iface = _FakeIface()
    plugin = GeoAIPlugin(iface)
    try:
        plugin.initProcessing()
        assert plugin.provider is None

        # Retry succeeds once duplicate is removed
        registry.addProvider.return_value = True
        plugin.initProcessing()
        assert isinstance(plugin.provider, GeoAIProcessingProvider)
    finally:
        plugin.unload()
        iface.mainWindow().close()


def test_regularize_preserves_subset_filter_and_export_preserves_gpkg_layer(
    monkeypatch,
):
    seen = {}

    def fake_run(action, params, **_kw):
        seen["action"] = action
        seen["params"] = params
        if action == "export_geotiff_tiles":
            return {"output_dir": params["out_folder"]}
        return {"output_path": params["output_path"]}

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)

    # 1. Regularize preserves both layername and subsetString
    reg_alg = GeoAIVectorRegularizationAlgorithm()
    reg_alg.initAlgorithm()
    filtered_layer = SimpleNamespace(
        source=lambda: "/tmp/city.gpkg|layername=buildings",
        subsetString=lambda: "district = 1",
    )
    reg_alg.processAlgorithm(
        {"INPUT": filtered_layer, "OUTPUT": "/tmp/out.gpkg"},
        context=None,
        feedback=_FakeFeedback(),
    )
    assert seen["params"]["input_path"] == "/tmp/city.gpkg"
    assert seen["params"]["layer"] == "buildings"
    assert seen["params"]["where"] == "district = 1"

    # 2. Mask-to-vector rejects ORTHOGONALIZE=True with nonzero SIMPLIFY_TOLERANCE
    m2v_alg = GeoAIMaskToVectorAlgorithm()
    m2v_alg.initAlgorithm()
    with pytest.raises(alg_mod.QgsProcessingException, match="SIMPLIFY_TOLERANCE"):
        m2v_alg.processAlgorithm(
            {
                "INPUT": "/tmp/mask.tif",
                "ORTHOGONALIZE": True,
                "SIMPLIFY_TOLERANCE": 5.0,
                "OUTPUT": "/tmp/mask.gpkg",
            },
            context=None,
            feedback=_FakeFeedback(),
        )

    # 3. Export training tiles preserves GeoPackage label layer selector
    exp_alg = GeoAIExportTrainingTilesAlgorithm()
    exp_alg.initAlgorithm()
    label_layer = SimpleNamespace(
        source=lambda: "/tmp/labels.gpkg|layername=buildings",
        subsetString=lambda: "",
    )
    exp_alg.processAlgorithm(
        {
            "INPUT_RASTER": "/tmp/img.tif",
            "INPUT_LABELS": label_layer,
            "OUTPUT_FOLDER": "/tmp/tiles",
        },
        context=None,
        feedback=_FakeFeedback(),
    )
    assert seen["action"] == "export_geotiff_tiles"
    assert seen["params"]["in_class_data"] == "/tmp/labels.gpkg"
    assert seen["params"]["in_class_layer"] == "buildings"


def test_export_geotiff_tiles_worker_extracts_selected_gpkg_layer(
    monkeypatch, tmp_path
):
    calls = {}

    class FakeGDF:
        def to_file(self, path, driver=None):
            calls["to_file"] = (path, driver)
            pathlib.Path(path).write_text("dummy", encoding="utf-8")

    fake_gpd = types.ModuleType("geopandas")
    fake_gpd.read_file = lambda path, **kw: (
        calls.setdefault("read_file", (path, kw)),
        FakeGDF(),
    )[1]
    fake_training = types.ModuleType("geoai.utils.training")
    fake_training.export_geotiff_tiles = lambda **kw: calls.setdefault("export", kw)

    monkeypatch.setitem(sys.modules, "geopandas", fake_gpd)
    monkeypatch.setitem(sys.modules, "geoai.utils.training", fake_training)
    monkeypatch.setattr(geoai_task_worker, "_emit", lambda _m: None)

    out_dir = str(tmp_path / "tiles")
    res = geoai_task_worker._task_export_geotiff_tiles(
        {
            "in_raster": "/tmp/img.tif",
            "out_folder": out_dir,
            "in_class_data": "/tmp/labels.gpkg",
            "in_class_layer": "buildings",
        }
    )
    assert res == {"output_dir": out_dir}
    assert calls["read_file"] == ("/tmp/labels.gpkg", {"layer": "buildings"})
    assert calls["export"]["in_class_data"].endswith("selected_labels.gpkg")
    assert "in_class_layer" not in calls["export"]


def test_clear_finished_after_cancel_still_recovers_and_releases_bridge(
    isolated_monitor,
):
    restored = []
    started = threading.Event()
    release = threading.Event()

    class SlowWorker(QThread):
        finished = pyqtSignal(str)
        error = pyqtSignal(str)
        progress = pyqtSignal(str)

        def cancel(self):
            release.set()

        def run(self):
            started.set()
            release.wait(timeout=2.0)

    parent = QObject()
    worker = SlowWorker()
    task_id = monitor_qthread_worker(
        parent,
        worker,
        "Clear-after-cancel task",
        prefix="clear-test",
        monitor=isolated_monitor,
        on_cancelled=lambda: restored.append(True),
    )
    bridge = worker._processing_monitor_bridge

    worker.start()
    assert started.wait(timeout=2.0)

    # Cancel then immediately clear finished history before the thread finishes.
    assert isolated_monitor.cancel_task(task_id) is True
    isolated_monitor.clear_finished()
    assert isolated_monitor.get(task_id) is None

    assert worker.wait(2000)
    for _ in range(50):
        QApplication.processEvents()
        if restored:
            break

    assert restored == [True]
    assert bridge._on_cancelled is None
    worker.deleteLater()


def test_reset_worker_peak_metrics_resets_cuda_and_skips_cpu(monkeypatch):
    reset_calls = []
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        reset_peak_memory_stats=lambda: reset_calls.append(1),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    worker_common.reset_worker_peak_metrics()
    assert reset_calls == [1]

    monkeypatch.setitem(sys.modules, "torch", None)
    worker_common.reset_worker_peak_metrics()
    assert reset_calls == [1]


def test_deepforest_and_moondream_cancel_suppresses_error_and_invalidates_client():
    from geoai.core.subprocess_client import SubprocessAbortedError
    from geoai.dialogs.deepforest_panel import (
        DeepForestDockWidget,
        DeepForestPredictWorker,
    )
    from geoai.dialogs.moondream import MoondreamDockWidget, MoondreamWorker

    # DeepForest: cancel suppresses SubprocessAbortedError and invalidates client
    aborted_df = SimpleNamespace(
        abort=lambda: None,
        close=lambda: None,
        predict_subprocess=lambda **_kw: (_ for _ in ()).throw(
            SubprocessAbortedError("aborted")
        ),
    )
    df_worker = DeepForestPredictWorker(aborted_df, "/tmp/img.tif", "Single Image")
    df_errors = []
    df_worker.error.connect(df_errors.append)
    df_worker.cancel()
    df_worker.run()
    assert df_errors == []

    df_panel = SimpleNamespace(
        predict_worker=df_worker,
        deepforest=aborted_df,
        progress_bar=SimpleNamespace(setVisible=lambda _v: None),
        model_status=SimpleNamespace(
            setText=lambda _t: None, setStyleSheet=lambda _s: None
        ),
        predict_btn=SimpleNamespace(setEnabled=lambda _v: None),
        predict_status_label=SimpleNamespace(
            setText=lambda _t: None, setStyleSheet=lambda _s: None
        ),
    )
    DeepForestDockWidget._on_prediction_cancelled(df_panel, df_worker, aborted_df)
    assert df_panel.deepforest is None

    # Moondream: cancel suppresses SubprocessAbortedError and invalidates client
    aborted_md = SimpleNamespace(
        abort=lambda: None,
        close=lambda: None,
        caption=lambda *_a, **_kw: (_ for _ in ()).throw(
            SubprocessAbortedError("aborted")
        ),
    )
    md_worker = MoondreamWorker(aborted_md, "Caption", "/tmp/img.tif")
    md_errors = []
    md_worker.error.connect(md_errors.append)
    md_worker.cancel()
    md_worker.run()
    assert md_errors == []

    run_btn_state = []
    md_panel = SimpleNamespace(
        worker=md_worker,
        moondream=aborted_md,
        current_image_path="/tmp/img.tif",
        progress_bar=SimpleNamespace(
            setRange=lambda _a, _b: None,
            setValue=lambda _v: None,
            setFormat=lambda _f: None,
        ),
        model_status=SimpleNamespace(
            setText=lambda _t: None, setStyleSheet=lambda _s: None
        ),
        run_btn=SimpleNamespace(setEnabled=run_btn_state.append),
    )
    MoondreamDockWidget._on_analysis_cancelled(md_panel, md_worker, aborted_md)
    assert md_panel.moondream is None
    assert run_btn_state == [False]
