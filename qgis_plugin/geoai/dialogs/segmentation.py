"""
Semantic Segmentation Dock Widget for GeoAI Plugin

This dock widget provides an interface for training semantic segmentation models
and running inference, combined in a single dockable panel.
"""

import inspect
import os
import shutil
import tempfile
import threading
import uuid
from typing import Optional

from qgis.PyQt.QtCore import Qt, QThread, QObject, pyqtSignal, pyqtSlot
from qgis.PyQt.QtWidgets import (
    QDockWidget,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QPushButton,
    QTextEdit,
    QFileDialog,
    QGroupBox,
    QFormLayout,
    QProgressBar,
    QMessageBox,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QTabWidget,
    QScrollArea,
)

from qgis.core import QgsProject, QgsVectorLayer, QgsRasterLayer
from qgis.gui import QgsMapLayerComboBox
from qgis.core import QgsMapLayerProxyModel

from .inference_range import InferenceRangeMixin
from ..core.processing_monitor import (
    TaskStatus,
    get_processing_monitor,
    task_context,
)

_LIVE_THREADS = set()


def _connect_native_finished(thread: QThread, slot) -> bool:
    """Connect ``slot`` to the native ``QThread.finished`` signal even if shadowed."""
    if isinstance(thread, QThread):
        QThread.finished.__get__(thread, QThread).connect(slot)
        return True
    connected = False
    for sig_name in ("finished", "error"):
        sig = getattr(thread, sig_name, None)
        if sig is not None:
            sig.connect(slot)
            connected = True
    return connected


def _keep_thread_alive(thread: QThread) -> None:
    """Keep a still-running worker thread referenced until it exits."""
    for sig_name in ("finished", "error", "exception", "progress", "epoch_progress"):
        sig = getattr(thread, sig_name, None)
        if sig is not None:
            try:
                sig.disconnect()
            except (TypeError, RuntimeError):
                pass

    def _drop(*_args):
        _LIVE_THREADS.discard(thread)

    _LIVE_THREADS.add(thread)
    _connect_native_finished(thread, _drop)
    if not thread.isRunning():
        _LIVE_THREADS.discard(thread)


def _call_run_geoai_task(
    run_fn, action, params, progress_callback=None, cancel_event=None
):
    """Invoke ``run_geoai_task``, forwarding ``cancel_event`` when supported."""
    kwargs = {"progress_callback": progress_callback}
    if cancel_event is not None:
        try:
            if "cancel_event" in inspect.signature(run_fn).parameters:
                kwargs["cancel_event"] = cancel_event
        except (TypeError, ValueError):
            pass
    return run_fn(action, params, **kwargs)


class TrainingWorker(QThread):
    """Worker thread for training segmentation models."""

    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    exception = pyqtSignal(object)
    progress = pyqtSignal(str)
    epoch_progress = pyqtSignal(int, int, str)  # current_epoch, total_epochs, metrics

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        output_dir: str,
        architecture: str,
        encoder_name: str,
        encoder_weights: str,
        num_channels: int,
        num_classes: int,
        batch_size: int,
        num_epochs: int,
        learning_rate: float,
        val_split: float,
        input_format: str = "directory",
        plot_curves: bool = False,
        checkpoint_path: Optional[str] = None,
        resume_training: bool = False,
        freeze_encoder: bool = False,
    ):
        """Initialize the training worker configuration."""
        super().__init__()
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.output_dir = output_dir
        self.architecture = architecture
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.val_split = val_split
        self.input_format = input_format
        self.plot_curves = plot_curves
        self.checkpoint_path = checkpoint_path
        self.resume_training = resume_training
        self.freeze_encoder = freeze_encoder
        self._epoch_pattern = None
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation of training."""
        self._cancel_event.set()

    def _parse_output_line(self, line: str):
        """Parse a line of output for epoch progress."""
        import re

        if self._epoch_pattern is None:
            self._epoch_pattern = re.compile(
                r"Epoch (\d+)/(\d+): Train Loss: ([\d.]+), Val Loss: ([\d.]+), "
                r"Val IoU: ([\d.]+), Val F1: ([\d.]+)"
            )

        match = self._epoch_pattern.search(line)
        if match:
            current_epoch = int(match.group(1))
            total_epochs = int(match.group(2))
            metrics = (
                f"Loss: {match.group(3)}, IoU: {match.group(5)}, F1: {match.group(6)}"
            )
            self.epoch_progress.emit(current_epoch, total_epochs, metrics)

    def run(self):
        """Execute the training."""
        try:
            from ..core.geoai_task_subprocess import run_geoai_task

            self.progress.emit("Starting training...")
            result = _call_run_geoai_task(
                run_geoai_task,
                "train_segmentation_model",
                {
                    "images_dir": self.images_dir,
                    "labels_dir": self.labels_dir,
                    "output_dir": self.output_dir,
                    "input_format": self.input_format,
                    "architecture": self.architecture,
                    "encoder_name": self.encoder_name,
                    "encoder_weights": (
                        self.encoder_weights if self.encoder_weights != "None" else None
                    ),
                    "num_channels": self.num_channels,
                    "num_classes": self.num_classes,
                    "batch_size": self.batch_size,
                    "num_epochs": self.num_epochs,
                    "learning_rate": self.learning_rate,
                    "val_split": self.val_split,
                    "verbose": True,
                    "plot_curves": self.plot_curves,
                    "checkpoint_path": self.checkpoint_path,
                    "resume_training": self.resume_training,
                    "freeze_encoder": self.freeze_encoder,
                },
                progress_callback=self._parse_output_line,
                cancel_event=self._cancel_event,
            )
            if not self._cancel_event.is_set():
                self.finished.emit(result["model_path"])

        except Exception as e:
            if not self._cancel_event.is_set():
                import traceback

                self.error.emit(f"{str(e)}\n\n{traceback.format_exc()}")
                self.exception.emit(e)


class TileExportWorker(QThread):
    """Worker thread for exporting training tiles."""

    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    exception = pyqtSignal(object)
    progress = pyqtSignal(str)

    def __init__(
        self,
        raster_path: str,
        vector_path: str,
        output_dir: str,
        tile_size: int,
        stride: int,
        buffer_radius: float,
        metadata_format: str = "PASCAL_VOC",
    ):
        """Initialize the tile export worker configuration."""
        super().__init__()
        self.raster_path = raster_path
        self.vector_path = vector_path
        self.output_dir = output_dir
        self.tile_size = tile_size
        self.stride = stride
        self.buffer_radius = buffer_radius
        self.metadata_format = metadata_format
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation of tile export."""
        self._cancel_event.set()

    def run(self):
        """Execute tile export."""
        try:
            from ..core.geoai_task_subprocess import run_geoai_task

            self.progress.emit(f"Exporting tiles in {self.metadata_format} format...")
            _call_run_geoai_task(
                run_geoai_task,
                "export_geotiff_tiles",
                {
                    "in_raster": self.raster_path,
                    "out_folder": self.output_dir,
                    "in_class_data": self.vector_path,
                    "tile_size": self.tile_size,
                    "stride": self.stride,
                    "buffer_radius": self.buffer_radius,
                    "metadata_format": self.metadata_format,
                },
                progress_callback=self.progress.emit,
                cancel_event=self._cancel_event,
            )

            if not self._cancel_event.is_set():
                self.finished.emit(self.output_dir)

        except Exception as e:
            if not self._cancel_event.is_set():
                import traceback

                self.error.emit(f"{str(e)}\n\n{traceback.format_exc()}")
                self.exception.emit(e)


class InferenceWorker(QThread):
    """Worker thread for running segmentation inference."""

    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    exception = pyqtSignal(object)
    progress = pyqtSignal(str)

    def __init__(
        self,
        input_path: str,
        output_path: str,
        model_path: str,
        architecture: str,
        encoder_name: str,
        num_channels: int,
        num_classes: int,
        window_size: int,
        overlap: int,
        batch_size: int,
        probability_path: Optional[str] = None,
        probability_threshold: Optional[float] = None,
        inference_bbox: Optional[list] = None,
        inference_bbox_crs: Optional[str] = None,
    ):
        """Initialize the inference worker configuration."""
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.model_path = model_path
        self.architecture = architecture
        self.encoder_name = encoder_name
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.window_size = window_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.probability_path = probability_path
        self.probability_threshold = probability_threshold
        self.inference_bbox = inference_bbox
        self.inference_bbox_crs = inference_bbox_crs
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation of inference."""
        self._cancel_event.set()

    def run(self):
        """Execute the inference."""
        temp_dir = None
        try:
            from ..core.geoai_task_subprocess import run_geoai_task

            self.progress.emit("Running inference...")
            input_path = self.input_path

            if self.inference_bbox is not None:
                temp_dir = tempfile.mkdtemp(prefix="geoai_inference_range_")
                clipped_input_path = os.path.join(temp_dir, "clip.tif")
                self.progress.emit("Clipping raster to selected range...")
                _call_run_geoai_task(
                    run_geoai_task,
                    "clip_raster_by_bbox",
                    {
                        "input_raster": self.input_path,
                        "output_raster": clipped_input_path,
                        "bbox": self.inference_bbox,
                        "bbox_type": "geo",
                        "bbox_crs": self.inference_bbox_crs,
                    },
                    progress_callback=self.progress.emit,
                    cancel_event=self._cancel_event,
                )
                input_path = clipped_input_path

            kwargs = {}
            if self.probability_path:
                kwargs["probability_path"] = self.probability_path
            if self.probability_threshold is not None:
                kwargs["probability_threshold"] = self.probability_threshold

            params = {
                "input_path": input_path,
                "output_path": self.output_path,
                "model_path": self.model_path,
                "architecture": self.architecture,
                "encoder_name": self.encoder_name,
                "num_channels": self.num_channels,
                "num_classes": self.num_classes,
                "window_size": self.window_size,
                "overlap": self.overlap,
                "batch_size": self.batch_size,
                **kwargs,
            }
            _call_run_geoai_task(
                run_geoai_task,
                "semantic_segmentation",
                params,
                progress_callback=self.progress.emit,
                cancel_event=self._cancel_event,
            )

            if not self._cancel_event.is_set():
                self.finished.emit(self.output_path)

        except Exception as e:
            if not self._cancel_event.is_set():
                import traceback

                self.error.emit(f"{str(e)}\n\n{traceback.format_exc()}")
                self.exception.emit(e)
        finally:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)


class VectorizeWorker(QThread):
    """Worker thread for vectorizing raster masks."""

    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    exception = pyqtSignal(object)
    progress = pyqtSignal(str)

    def __init__(
        self,
        mask_path: str,
        output_path: str,
        epsilon: float = 2.0,
        min_area: Optional[float] = None,
    ):
        """Initialize the vectorization worker configuration."""
        super().__init__()
        self.mask_path = mask_path
        self.output_path = output_path
        self.epsilon = epsilon
        self.min_area = min_area
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation of vectorization."""
        self._cancel_event.set()

    def run(self):
        """Execute vectorization."""
        try:
            from ..core.geoai_task_subprocess import run_geoai_task

            self.progress.emit("Vectorizing mask...")
            _call_run_geoai_task(
                run_geoai_task,
                "vectorize_mask",
                {
                    "mask_path": self.mask_path,
                    "output_path": self.output_path,
                    "epsilon": self.epsilon,
                    "min_area": self.min_area,
                },
                progress_callback=self.progress.emit,
                cancel_event=self._cancel_event,
            )

            if not self._cancel_event.is_set():
                self.finished.emit(self.output_path)

        except Exception as e:
            if not self._cancel_event.is_set():
                import traceback

                self.error.emit(f"{str(e)}\n\n{traceback.format_exc()}")
                self.exception.emit(e)


class SmoothVectorWorker(QThread):
    """Worker thread for smoothing vector data."""

    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    exception = pyqtSignal(object)
    progress = pyqtSignal(str)

    def __init__(
        self,
        mask_path: str,
        output_path: str,
        smooth_iterations: int = 3,
        min_area: Optional[float] = None,
        simplify_tolerance: Optional[float] = None,
    ):
        """Initialize the smoothing worker configuration."""
        super().__init__()
        self.mask_path = mask_path
        self.output_path = output_path
        self.smooth_iterations = smooth_iterations
        self.min_area = min_area
        self.simplify_tolerance = simplify_tolerance
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation of smoothing."""
        self._cancel_event.set()

    def run(self):
        """Execute smoothing."""
        try:
            from ..core.geoai_task_subprocess import run_geoai_task

            _call_run_geoai_task(
                run_geoai_task,
                "smooth_vector",
                {
                    "mask_path": self.mask_path,
                    "output_path": self.output_path,
                    "smooth_iterations": self.smooth_iterations,
                    "min_area": self.min_area,
                    "simplify_tolerance": self.simplify_tolerance,
                },
                progress_callback=self.progress.emit,
                cancel_event=self._cancel_event,
            )

            if not self._cancel_event.is_set():
                self.finished.emit(self.output_path)

        except Exception as e:
            if not self._cancel_event.is_set():
                import traceback

                self.error.emit(f"{str(e)}\n\n{traceback.format_exc()}")
                self.exception.emit(e)


class _MonitorSignalBridge(QObject):
    """Deliver worker monitor callbacks on the dock widget's thread."""

    def __init__(self, monitor, task_id, parent=None, on_cancelled=None):
        """Initialize the bridge for queued monitor callbacks."""
        super().__init__(parent)
        self._monitor = monitor
        self._task_id = task_id
        self._on_cancelled = on_cancelled
        self._was_cancelled = False
        self._cancel_notified = False

    def mark_cancelled(self):
        """Record cancellation independently of removable monitor task history."""
        self._was_cancelled = True

    @pyqtSlot()
    def started(self):
        """Forward worker start to the processing monitor."""
        self._monitor.start(self._task_id)

    @pyqtSlot(str)
    def progress(self, message):
        """Forward worker progress text to the processing monitor."""
        self._monitor.progress(self._task_id, str(message))

    @pyqtSlot(int, int, str)
    def epoch_progress(self, current, total, _metrics):
        """Forward epoch progress as a bounded percentage."""
        percent = round(current * 100 / total) if total else None
        self._monitor.progress(
            self._task_id,
            f"Epoch {current}/{total}",
            percent,
        )

    @pyqtSlot(str)
    def finished(self, _result):
        """Forward successful worker completion to the monitor."""
        self._monitor.complete(self._task_id)

    @pyqtSlot(object)
    def exception(self, error):
        """Forward a worker exception to the monitor."""
        self._monitor.fail(self._task_id, error)

    @pyqtSlot()
    def thread_finished(self):
        """Run cancellation recovery if needed and release bridge references."""
        callback = self._on_cancelled
        self._on_cancelled = None
        try:
            if callback is not None and not self._cancel_notified:
                task = self._monitor.get(self._task_id)
                if self._was_cancelled or (
                    task is not None and task.status == TaskStatus.CANCELLED
                ):
                    self._cancel_notified = True
                    callback()
        finally:
            self.deleteLater()


class SegmentationDockWidget(InferenceRangeMixin, QDockWidget):
    """Dockable widget for segmentation training and inference."""

    def __init__(self, iface, parent=None):
        """Initialize the segmentation dock widget.

        Args:
            iface: QGIS interface instance.
            parent: Parent widget.
        """
        super().__init__("GeoAI - Semantic Segmentation", parent)
        self.iface = iface
        self.train_worker = None
        self.tile_worker = None
        self.inference_worker = None
        self.vectorize_worker = None
        self.smooth_worker = None
        self.last_output_path = None
        self.inference_range_tool = None
        self.previous_map_tool = None
        self.inference_bbox = None
        self.inference_bbox_crs = None
        self.inference_range_layer_source = None
        self._processing_monitor = get_processing_monitor()

        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.setup_ui()
        self.connect_signals()

    def _monitor_worker(
        self,
        worker,
        task_name,
        progress_signal=None,
        epoch_progress_signal=None,
        on_cancelled=None,
    ):
        """Connect an existing QThread worker to the AI Processing Monitor."""
        task_id = f"segmentation-{uuid.uuid4().hex}"
        monitor = self._processing_monitor
        monitor.submit(task_id, task_name)
        bridge = _MonitorSignalBridge(monitor, task_id, self, on_cancelled=on_cancelled)
        if hasattr(worker, "cancel") and callable(getattr(worker, "cancel")):

            def _wrapped_cancel(_cb=worker.cancel, _bridge=bridge):
                _bridge.mark_cancelled()
                _cb()

            monitor.register_cancel_callback(task_id, _wrapped_cancel)
        orig_run = getattr(worker, "run", None)
        if callable(orig_run) and not getattr(worker, "_monitor_run_wrapped", False):

            def _monitored_run(_orig=orig_run, _tid=task_id):
                with task_context(_tid):
                    return _orig()

            worker.run = _monitored_run
            worker._monitor_run_wrapped = True
        worker.started.connect(bridge.started)
        if progress_signal is None:
            progress_signal = worker.progress
        progress_signal.connect(bridge.progress)
        if epoch_progress_signal is not None:
            epoch_progress_signal.connect(bridge.epoch_progress)
        worker.finished.connect(bridge.finished)
        worker.exception.connect(bridge.exception)
        if isinstance(worker, QThread):
            QThread.finished.__get__(worker, QThread).connect(bridge.thread_finished)
        worker._processing_monitor_bridge = bridge
        worker._processing_monitor_task_id = task_id
        return task_id

    def setup_ui(self):
        """Set up the user interface."""
        # Consistent height for all input elements (24px)
        self.input_height = 24
        self.combo_style = f"QComboBox {{ min-height: {self.input_height}px; max-height: {self.input_height}px; }}"
        self.line_style = f"QLineEdit {{ min-height: {self.input_height}px; max-height: {self.input_height}px; }}"
        self.btn_style = f"QPushButton {{ min-height: {self.input_height}px; max-height: {self.input_height}px; }}"
        self.spin_style = f"QSpinBox, QDoubleSpinBox {{ min-height: {self.input_height}px; max-height: {self.input_height}px; }}"

        # Main scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        main_widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # Tab widget
        self.tab_widget = QTabWidget()

        # Tab 1: Create Training Data
        self.create_data_tab = QWidget()
        self.setup_create_data_tab()
        self.tab_widget.addTab(self.create_data_tab, "1. Create Data")

        # Tab 2: Train Model
        self.train_tab = QWidget()
        self.setup_train_tab()
        self.tab_widget.addTab(self.train_tab, "2. Train")

        # Tab 3: Inference
        self.inference_tab = QWidget()
        self.setup_inference_tab()
        self.tab_widget.addTab(self.inference_tab, "3. Inference")

        layout.addWidget(self.tab_widget)

        # Log output
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)

        main_widget.setLayout(layout)
        scroll.setWidget(main_widget)
        self.setWidget(scroll)

        self.setMinimumWidth(350)

    def setup_create_data_tab(self):
        """Set up the Create Training Data tab."""
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # Input Data Group
        input_group = QGroupBox("Input Data")
        input_layout = QFormLayout()
        input_layout.setSpacing(5)

        # Raster input
        raster_layout = QHBoxLayout()
        self.raster_layer_combo = QgsMapLayerComboBox()
        self.raster_layer_combo.setFilters(QgsMapLayerProxyModel.RasterLayer)
        self.raster_layer_combo.setFixedHeight(self.input_height)
        raster_layout.addWidget(self.raster_layer_combo)
        self.raster_browse_btn = QPushButton("...")
        self.raster_browse_btn.setFixedSize(30, self.input_height)
        raster_layout.addWidget(self.raster_browse_btn)
        input_layout.addRow("Raster:", raster_layout)

        self.raster_path_edit = QLineEdit()
        self.raster_path_edit.setPlaceholderText("Or path to raster...")
        self.raster_path_edit.setStyleSheet(self.line_style)
        input_layout.addRow("", self.raster_path_edit)

        # Vector input
        vector_layout = QHBoxLayout()
        self.vector_layer_combo = QgsMapLayerComboBox()
        self.vector_layer_combo.setFilters(QgsMapLayerProxyModel.VectorLayer)
        self.vector_layer_combo.setFixedHeight(self.input_height)
        vector_layout.addWidget(self.vector_layer_combo)
        self.vector_browse_btn = QPushButton("...")
        self.vector_browse_btn.setFixedSize(30, self.input_height)
        vector_layout.addWidget(self.vector_browse_btn)
        input_layout.addRow("Labels:", vector_layout)

        self.vector_path_edit = QLineEdit()
        self.vector_path_edit.setPlaceholderText("Or path to vector...")
        self.vector_path_edit.setStyleSheet(self.line_style)
        input_layout.addRow("", self.vector_path_edit)

        input_group.setLayout(input_layout)
        layout.addWidget(input_group)

        # Tile Settings Group
        tile_group = QGroupBox("Tile Settings")
        tile_layout = QFormLayout()
        tile_layout.setSpacing(5)

        self.tile_size_spin = QSpinBox()
        self.tile_size_spin.setRange(64, 2048)
        self.tile_size_spin.setValue(512)
        self.tile_size_spin.setSingleStep(64)
        self.tile_size_spin.setStyleSheet(self.spin_style)
        tile_layout.addRow("Tile Size:", self.tile_size_spin)

        self.stride_spin = QSpinBox()
        self.stride_spin.setRange(32, 1024)
        self.stride_spin.setValue(256)
        self.stride_spin.setSingleStep(32)
        self.stride_spin.setStyleSheet(self.spin_style)
        tile_layout.addRow("Stride:", self.stride_spin)

        self.buffer_spin = QDoubleSpinBox()
        self.buffer_spin.setRange(0, 100)
        self.buffer_spin.setValue(0)
        self.buffer_spin.setDecimals(2)
        self.buffer_spin.setStyleSheet(self.spin_style)
        tile_layout.addRow("Buffer:", self.buffer_spin)

        # Export format selection
        self.tile_export_format_combo = QComboBox()
        self.tile_export_format_combo.setStyleSheet(self.combo_style)
        self.tile_export_format_combo.addItems(["PASCAL_VOC", "COCO", "YOLO"])
        self.tile_export_format_combo.setToolTip(
            "Export format for training data:\n"
            "- PASCAL_VOC: XML annotation files (default)\n"
            "- COCO: JSON annotation file (for instance segmentation)\n"
            "- YOLO: Text files with normalized coordinates"
        )
        tile_layout.addRow("Format:", self.tile_export_format_combo)

        tile_group.setLayout(tile_layout)
        layout.addWidget(tile_group)

        # Output Group
        output_group = QGroupBox("Output")
        output_layout = QFormLayout()
        output_layout.setSpacing(5)

        output_dir_layout = QHBoxLayout()
        self.tile_output_dir_edit = QLineEdit()
        self.tile_output_dir_edit.setPlaceholderText("Output directory...")
        self.tile_output_dir_edit.setStyleSheet(self.line_style)
        output_dir_layout.addWidget(self.tile_output_dir_edit)
        self.tile_output_browse_btn = QPushButton("...")
        self.tile_output_browse_btn.setFixedSize(30, self.input_height)
        output_dir_layout.addWidget(self.tile_output_browse_btn)
        output_layout.addRow("Output:", output_dir_layout)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group)

        # Export button
        btn_layout = QHBoxLayout()
        self.export_tiles_btn = QPushButton("Export Tiles")
        self.export_tiles_btn.setStyleSheet(self.btn_style)
        btn_layout.addWidget(self.export_tiles_btn)
        self.tile_progress = QProgressBar()
        self.tile_progress.setMaximumHeight(18)
        btn_layout.addWidget(self.tile_progress)
        layout.addLayout(btn_layout)

        layout.addStretch()
        self.create_data_tab.setLayout(layout)

    def setup_train_tab(self):
        """Set up the Train Model tab."""
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # Training Data Group
        data_group = QGroupBox("Training Data")
        data_layout = QFormLayout()
        data_layout.setSpacing(5)

        self.input_format_combo = QComboBox()
        self.input_format_combo.setStyleSheet(self.combo_style)
        self.input_format_combo.addItems(["directory", "coco", "yolo"])
        data_layout.addRow("Format:", self.input_format_combo)

        images_layout = QHBoxLayout()
        self.images_dir_edit = QLineEdit()
        self.images_dir_edit.setPlaceholderText("Images directory...")
        self.images_dir_edit.setStyleSheet(self.line_style)
        images_layout.addWidget(self.images_dir_edit)
        self.images_browse_btn = QPushButton("...")
        self.images_browse_btn.setFixedSize(30, self.input_height)
        images_layout.addWidget(self.images_browse_btn)
        data_layout.addRow("Images:", images_layout)

        labels_layout = QHBoxLayout()
        self.labels_dir_edit = QLineEdit()
        self.labels_dir_edit.setPlaceholderText("Labels directory...")
        self.labels_dir_edit.setStyleSheet(self.line_style)
        labels_layout.addWidget(self.labels_dir_edit)
        self.labels_browse_btn = QPushButton("...")
        self.labels_browse_btn.setFixedSize(30, self.input_height)
        labels_layout.addWidget(self.labels_browse_btn)
        data_layout.addRow("Labels:", labels_layout)

        data_group.setLayout(data_layout)
        layout.addWidget(data_group)

        # Model Architecture Group
        arch_group = QGroupBox("Model")
        arch_layout = QFormLayout()
        arch_layout.setSpacing(5)

        self.architecture_combo = QComboBox()
        self.architecture_combo.setStyleSheet(self.combo_style)
        self.architecture_combo.addItems(
            [
                "unet",
                "unetplusplus",
                "deeplabv3",
                "deeplabv3plus",
                "fpn",
                "pspnet",
                "linknet",
                "manet",
                "pan",
                "upernet",
                "segformer",
            ]
        )
        arch_layout.addRow("Architecture:", self.architecture_combo)

        self.encoder_combo = QComboBox()
        self.encoder_combo.setStyleSheet(self.combo_style)
        self.encoder_combo.addItems(
            [
                "resnet18",
                "resnet34",
                "resnet50",
                "resnet101",
                "resnet152",
                "resnext50_32x4d",
                "resnext101_32x4d",
                "efficientnet-b0",
                "efficientnet-b1",
                "efficientnet-b2",
                "efficientnet-b3",
                "efficientnet-b4",
                "efficientnet-b5",
                "mobilenet_v2",
                "mobileone_s0",
                "mobileone_s1",
                "vgg16",
                "vgg19",
                "densenet121",
                "densenet169",
                "mit_b0",
                "mit_b1",
                "mit_b2",
            ]
        )
        self.encoder_combo.setCurrentText("resnet34")
        arch_layout.addRow("Encoder:", self.encoder_combo)

        self.encoder_weights_combo = QComboBox()
        self.encoder_weights_combo.setStyleSheet(self.combo_style)
        self.encoder_weights_combo.addItems(
            ["imagenet", "ssl", "swsl", "advprop", "noisy-student", "None"]
        )
        arch_layout.addRow("Weights:", self.encoder_weights_combo)

        self.num_channels_spin = QSpinBox()
        self.num_channels_spin.setRange(1, 12)
        self.num_channels_spin.setValue(3)
        self.num_channels_spin.setStyleSheet(self.spin_style)
        arch_layout.addRow("Channels:", self.num_channels_spin)

        self.num_classes_spin = QSpinBox()
        self.num_classes_spin.setRange(2, 100)
        self.num_classes_spin.setValue(2)
        self.num_classes_spin.setStyleSheet(self.spin_style)
        arch_layout.addRow("Classes:", self.num_classes_spin)

        arch_group.setLayout(arch_layout)
        layout.addWidget(arch_group)

        # Training Parameters Group
        params_group = QGroupBox("Parameters")
        params_layout = QFormLayout()
        params_layout.setSpacing(5)

        self.batch_size_spin = QSpinBox()
        self.batch_size_spin.setRange(1, 64)
        self.batch_size_spin.setValue(8)
        self.batch_size_spin.setStyleSheet(self.spin_style)
        params_layout.addRow("Batch Size:", self.batch_size_spin)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 1000)
        self.epochs_spin.setValue(50)
        self.epochs_spin.setStyleSheet(self.spin_style)
        params_layout.addRow("Epochs:", self.epochs_spin)

        self.learning_rate_spin = QDoubleSpinBox()
        self.learning_rate_spin.setDecimals(6)  # Must set decimals before setValue
        self.learning_rate_spin.setRange(0.00001, 1.0)
        self.learning_rate_spin.setValue(0.001)
        self.learning_rate_spin.setSingleStep(0.0001)
        self.learning_rate_spin.setStyleSheet(self.spin_style)
        params_layout.addRow("LR:", self.learning_rate_spin)

        self.val_split_spin = QDoubleSpinBox()
        self.val_split_spin.setRange(0.0, 0.5)
        self.val_split_spin.setValue(0.2)
        self.val_split_spin.setDecimals(2)
        self.val_split_spin.setStyleSheet(self.spin_style)
        params_layout.addRow("Val Split:", self.val_split_spin)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        # Output Group
        output_group = QGroupBox("Output")
        output_layout = QFormLayout()
        output_layout.setSpacing(5)

        model_output_layout = QHBoxLayout()
        self.model_output_dir_edit = QLineEdit()
        self.model_output_dir_edit.setPlaceholderText("Output directory...")
        self.model_output_dir_edit.setStyleSheet(self.line_style)
        model_output_layout.addWidget(self.model_output_dir_edit)
        self.model_output_browse_btn = QPushButton("...")
        self.model_output_browse_btn.setFixedSize(30, self.input_height)
        model_output_layout.addWidget(self.model_output_browse_btn)
        output_layout.addRow("Output:", model_output_layout)

        self.plot_curves_check = QCheckBox("Save training curves plot")
        self.plot_curves_check.setChecked(True)
        output_layout.addRow("", self.plot_curves_check)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group)

        # Fine-tuning Group (Optional)
        finetune_group = QGroupBox("Fine-tuning (Optional)")
        finetune_layout = QFormLayout()
        finetune_layout.setSpacing(5)

        checkpoint_layout = QHBoxLayout()
        self.checkpoint_path_edit = QLineEdit()
        self.checkpoint_path_edit.setPlaceholderText(
            "Path to pretrained model (.pth)..."
        )
        self.checkpoint_path_edit.setStyleSheet(self.line_style)
        checkpoint_layout.addWidget(self.checkpoint_path_edit)
        self.checkpoint_browse_btn = QPushButton("...")
        self.checkpoint_browse_btn.setFixedSize(30, self.input_height)
        checkpoint_layout.addWidget(self.checkpoint_browse_btn)
        finetune_layout.addRow("Checkpoint:", checkpoint_layout)

        self.resume_training_check = QCheckBox("Resume training (load optimizer state)")
        self.resume_training_check.setEnabled(False)
        finetune_layout.addRow("", self.resume_training_check)

        self.freeze_encoder_check = QCheckBox("Freeze encoder (train decoder only)")
        self.freeze_encoder_check.setEnabled(False)
        finetune_layout.addRow("", self.freeze_encoder_check)

        finetune_group.setLayout(finetune_layout)
        layout.addWidget(finetune_group)

        # Train button
        btn_layout = QHBoxLayout()
        self.train_btn = QPushButton("Start Training")
        self.train_btn.setStyleSheet(self.btn_style)
        btn_layout.addWidget(self.train_btn)
        self.train_progress = QProgressBar()
        self.train_progress.setMaximumHeight(18)
        btn_layout.addWidget(self.train_progress)
        layout.addLayout(btn_layout)

        layout.addStretch()
        self.train_tab.setLayout(layout)

    def setup_inference_tab(self):
        """Set up the Inference tab."""
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # Input Group
        input_group = QGroupBox("Input")
        input_layout = QFormLayout()
        input_layout.setSpacing(5)

        raster_layout = QHBoxLayout()
        self.inf_raster_layer_combo = QgsMapLayerComboBox()
        self.inf_raster_layer_combo.setFilters(QgsMapLayerProxyModel.RasterLayer)
        self.inf_raster_layer_combo.setFixedHeight(self.input_height)
        raster_layout.addWidget(self.inf_raster_layer_combo)
        self.inf_raster_browse_btn = QPushButton("...")
        self.inf_raster_browse_btn.setFixedSize(30, self.input_height)
        raster_layout.addWidget(self.inf_raster_browse_btn)
        input_layout.addRow("Raster:", raster_layout)

        self.inf_raster_path_edit = QLineEdit()
        self.inf_raster_path_edit.setPlaceholderText("Or path to raster...")
        self.inf_raster_path_edit.setStyleSheet(self.line_style)
        input_layout.addRow("", self.inf_raster_path_edit)

        input_group.setLayout(input_layout)
        layout.addWidget(input_group)

        # Inference Range Group
        range_group = QGroupBox("Inference Range")
        range_layout = QFormLayout()
        range_layout.setSpacing(5)

        range_button_layout = QHBoxLayout()
        self.draw_range_btn = QPushButton("Draw Range")
        self.draw_range_btn.setCheckable(True)
        self.draw_range_btn.setStyleSheet(self.btn_style)
        range_button_layout.addWidget(self.draw_range_btn)

        self.clear_range_btn = QPushButton("Clear")
        self.clear_range_btn.setStyleSheet(self.btn_style)
        range_button_layout.addWidget(self.clear_range_btn)
        range_layout.addRow("Range:", range_button_layout)

        self.range_status_label = QLabel("Full raster")
        range_layout.addRow("", self.range_status_label)

        range_group.setLayout(range_layout)
        layout.addWidget(range_group)

        # Model Group
        model_group = QGroupBox("Model")
        model_layout = QFormLayout()
        model_layout.setSpacing(5)

        model_path_layout = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("Model path (.pth)...")
        self.model_path_edit.setStyleSheet(self.line_style)
        model_path_layout.addWidget(self.model_path_edit)
        self.model_browse_btn = QPushButton("...")
        self.model_browse_btn.setFixedSize(30, self.input_height)
        model_path_layout.addWidget(self.model_browse_btn)
        model_layout.addRow("Model:", model_path_layout)

        self.inf_architecture_combo = QComboBox()
        self.inf_architecture_combo.setStyleSheet(self.combo_style)
        self.inf_architecture_combo.addItems(
            [
                "unet",
                "unetplusplus",
                "deeplabv3",
                "deeplabv3plus",
                "fpn",
                "pspnet",
                "linknet",
                "manet",
                "pan",
                "upernet",
                "segformer",
            ]
        )
        model_layout.addRow("Arch:", self.inf_architecture_combo)

        self.inf_encoder_combo = QComboBox()
        self.inf_encoder_combo.setStyleSheet(self.combo_style)
        self.inf_encoder_combo.addItems(
            [
                "resnet18",
                "resnet34",
                "resnet50",
                "resnet101",
                "resnet152",
                "resnext50_32x4d",
                "resnext101_32x4d",
                "efficientnet-b0",
                "efficientnet-b1",
                "efficientnet-b2",
                "efficientnet-b3",
                "efficientnet-b4",
                "efficientnet-b5",
                "mobilenet_v2",
                "mobileone_s0",
                "mobileone_s1",
                "vgg16",
                "vgg19",
                "densenet121",
                "densenet169",
                "mit_b0",
                "mit_b1",
                "mit_b2",
            ]
        )
        self.inf_encoder_combo.setCurrentText("resnet34")
        model_layout.addRow("Encoder:", self.inf_encoder_combo)

        self.inf_num_channels_spin = QSpinBox()
        self.inf_num_channels_spin.setRange(1, 12)
        self.inf_num_channels_spin.setValue(3)
        self.inf_num_channels_spin.setStyleSheet(self.spin_style)
        model_layout.addRow("Channels:", self.inf_num_channels_spin)

        self.inf_num_classes_spin = QSpinBox()
        self.inf_num_classes_spin.setRange(2, 100)
        self.inf_num_classes_spin.setValue(2)
        self.inf_num_classes_spin.setStyleSheet(self.spin_style)
        model_layout.addRow("Classes:", self.inf_num_classes_spin)

        model_group.setLayout(model_layout)
        layout.addWidget(model_group)

        # Inference Settings Group
        settings_group = QGroupBox("Settings")
        settings_layout = QFormLayout()
        settings_layout.setSpacing(5)

        self.window_size_spin = QSpinBox()
        self.window_size_spin.setRange(64, 2048)
        self.window_size_spin.setValue(512)
        self.window_size_spin.setStyleSheet(self.spin_style)
        settings_layout.addRow("Window:", self.window_size_spin)

        self.overlap_spin = QSpinBox()
        self.overlap_spin.setRange(0, 1024)
        self.overlap_spin.setValue(256)
        self.overlap_spin.setStyleSheet(self.spin_style)
        settings_layout.addRow("Overlap:", self.overlap_spin)

        self.inf_batch_size_spin = QSpinBox()
        self.inf_batch_size_spin.setRange(1, 64)
        self.inf_batch_size_spin.setValue(4)
        self.inf_batch_size_spin.setStyleSheet(self.spin_style)
        settings_layout.addRow("Batch:", self.inf_batch_size_spin)

        self.threshold_check = QCheckBox("Use threshold")
        settings_layout.addRow("", self.threshold_check)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setValue(0.5)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setEnabled(False)
        self.threshold_spin.setStyleSheet(self.spin_style)
        settings_layout.addRow("Threshold:", self.threshold_spin)

        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)

        # Output Group
        output_group = QGroupBox("Output")
        output_layout = QFormLayout()
        output_layout.setSpacing(5)

        output_path_layout = QHBoxLayout()
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setPlaceholderText("Output mask path...")
        self.output_path_edit.setStyleSheet(self.line_style)
        output_path_layout.addWidget(self.output_path_edit)
        self.output_browse_btn = QPushButton("...")
        self.output_browse_btn.setFixedSize(30, self.input_height)
        output_path_layout.addWidget(self.output_browse_btn)
        output_layout.addRow("Output:", output_path_layout)

        self.add_to_map_check = QCheckBox("Add result to map")
        self.add_to_map_check.setChecked(True)
        output_layout.addRow("", self.add_to_map_check)

        self.save_probability_check = QCheckBox("Save probability map")
        self.save_probability_check.setChecked(False)
        output_layout.addRow("", self.save_probability_check)

        prob_output_layout = QHBoxLayout()
        self.probability_path_edit = QLineEdit()
        self.probability_path_edit.setPlaceholderText("Probability output path...")
        self.probability_path_edit.setStyleSheet(self.line_style)
        self.probability_path_edit.setEnabled(False)
        prob_output_layout.addWidget(self.probability_path_edit)
        self.probability_browse_btn = QPushButton("...")
        self.probability_browse_btn.setFixedSize(30, self.input_height)
        self.probability_browse_btn.setEnabled(False)
        prob_output_layout.addWidget(self.probability_browse_btn)
        output_layout.addRow("Prob:", prob_output_layout)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group)

        # Run button
        btn_layout = QHBoxLayout()
        self.run_inference_btn = QPushButton("Run Inference")
        self.run_inference_btn.setStyleSheet(self.btn_style)
        btn_layout.addWidget(self.run_inference_btn)
        self.inference_progress = QProgressBar()
        self.inference_progress.setMaximumHeight(18)
        btn_layout.addWidget(self.inference_progress)
        layout.addLayout(btn_layout)

        # Vectorize Group
        vectorize_group = QGroupBox("Vectorize (Optional)")
        vectorize_layout = QFormLayout()
        vectorize_layout.setSpacing(5)

        # Mode selection: Regularize vs Smooth
        self.vectorize_mode_combo = QComboBox()
        self.vectorize_mode_combo.setStyleSheet(self.combo_style)
        self.vectorize_mode_combo.addItems(
            ["Regularize (buildings)", "Smooth (natural features)"]
        )
        self.vectorize_mode_combo.currentIndexChanged.connect(
            self.on_vectorize_mode_changed
        )
        vectorize_layout.addRow("Mode:", self.vectorize_mode_combo)

        # Regularize options (visible by default)
        self.epsilon_spin = QDoubleSpinBox()
        self.epsilon_spin.setRange(0.0, 100.0)
        self.epsilon_spin.setValue(2.0)
        self.epsilon_spin.setStyleSheet(self.spin_style)
        self.epsilon_spin.setToolTip(
            "Douglas-Peucker tolerance for orthogonalization (suitable for buildings)"
        )
        vectorize_layout.addRow("Epsilon:", self.epsilon_spin)

        # Smooth options (hidden by default)
        self.smooth_iterations_spin = QSpinBox()
        self.smooth_iterations_spin.setRange(1, 20)
        self.smooth_iterations_spin.setValue(3)
        self.smooth_iterations_spin.setStyleSheet(self.spin_style)
        self.smooth_iterations_spin.setToolTip(
            "Number of smoothing iterations (suitable for natural features like water)"
        )
        self.smooth_iterations_spin.setVisible(False)
        vectorize_layout.addRow("Iterations:", self.smooth_iterations_spin)
        # Store reference to the label for visibility toggle
        self._smooth_iterations_label = vectorize_layout.labelForField(
            self.smooth_iterations_spin
        )
        self._smooth_iterations_label.setVisible(False)

        # Store reference to epsilon label for visibility toggle
        self._epsilon_label = vectorize_layout.labelForField(self.epsilon_spin)

        self.min_area_spin = QDoubleSpinBox()
        self.min_area_spin.setRange(0.0, 10000.0)
        self.min_area_spin.setValue(0.0)
        self.min_area_spin.setSuffix(" m²")
        self.min_area_spin.setStyleSheet(self.spin_style)
        vectorize_layout.addRow("Min Area:", self.min_area_spin)

        vector_output_layout = QHBoxLayout()
        self.vector_output_edit = QLineEdit()
        self.vector_output_edit.setPlaceholderText("Vector output...")
        self.vector_output_edit.setStyleSheet(self.line_style)
        vector_output_layout.addWidget(self.vector_output_edit)
        self.vector_output_browse_btn = QPushButton("...")
        self.vector_output_browse_btn.setFixedSize(30, self.input_height)
        vector_output_layout.addWidget(self.vector_output_browse_btn)
        vectorize_layout.addRow("Output:", vector_output_layout)

        self.vectorize_btn = QPushButton("Vectorize")
        self.vectorize_btn.setEnabled(False)
        self.vectorize_btn.setStyleSheet(self.btn_style)
        vectorize_layout.addRow("", self.vectorize_btn)

        vectorize_group.setLayout(vectorize_layout)
        layout.addWidget(vectorize_group)

        layout.addStretch()
        self.inference_tab.setLayout(layout)

    def connect_signals(self):
        """Connect widget signals to slots."""
        # Tab changes - auto-fill from previous steps
        self.tab_widget.currentChanged.connect(self.on_tab_changed)

        # Create Data tab
        self.raster_browse_btn.clicked.connect(self.browse_raster)
        self.vector_browse_btn.clicked.connect(self.browse_vector)
        self.tile_output_browse_btn.clicked.connect(self.browse_tile_output)
        self.export_tiles_btn.clicked.connect(self.export_tiles)

        # Train tab
        self.images_browse_btn.clicked.connect(self.browse_images_dir)
        self.labels_browse_btn.clicked.connect(self.browse_labels_dir)
        self.model_output_browse_btn.clicked.connect(self.browse_model_output)
        self.checkpoint_browse_btn.clicked.connect(self.browse_checkpoint)
        self.checkpoint_path_edit.textChanged.connect(self._on_checkpoint_path_changed)
        self.train_btn.clicked.connect(self.start_training)

        # Inference tab
        self.inf_raster_browse_btn.clicked.connect(self.browse_inf_raster)
        self.inf_raster_layer_combo.layerChanged.connect(self.clear_inference_range)
        self.inf_raster_path_edit.textChanged.connect(self.clear_inference_range)
        self.draw_range_btn.clicked.connect(self.start_inference_range_tool)
        self.clear_range_btn.clicked.connect(self.clear_inference_range)
        self.model_browse_btn.clicked.connect(self.browse_model)
        self.output_browse_btn.clicked.connect(self.browse_output)
        self.vector_output_browse_btn.clicked.connect(self.browse_vector_output)
        self.threshold_check.toggled.connect(self.threshold_spin.setEnabled)
        self.save_probability_check.toggled.connect(self.on_probability_check_toggled)
        self.probability_browse_btn.clicked.connect(self.browse_probability)
        self.run_inference_btn.clicked.connect(self.run_inference)
        self.vectorize_btn.clicked.connect(self.vectorize_mask)

        # Sync architecture and encoder between train and inference tabs
        self.architecture_combo.currentTextChanged.connect(
            self.sync_architecture_to_inference
        )
        self.encoder_combo.currentTextChanged.connect(self.sync_encoder_to_inference)
        self.num_channels_spin.valueChanged.connect(self.sync_channels_to_inference)
        self.num_classes_spin.valueChanged.connect(self.sync_classes_to_inference)

    def on_tab_changed(self, index):
        """Handle tab change - auto-fill inputs from previous steps."""
        if index == 1:  # Train tab
            # Auto-fill from Create Data tab if empty
            if not self.images_dir_edit.text() and self.tile_output_dir_edit.text():
                output_dir = self.tile_output_dir_edit.text()
                self.images_dir_edit.setText(os.path.join(output_dir, "images"))
                self.labels_dir_edit.setText(os.path.join(output_dir, "labels"))

            # Auto-suggest model output directory
            if (
                not self.model_output_dir_edit.text()
                and self.tile_output_dir_edit.text()
            ):
                output_dir = self.tile_output_dir_edit.text()
                parent_dir = os.path.dirname(output_dir)
                self.model_output_dir_edit.setText(os.path.join(parent_dir, "models"))

        elif index == 2:  # Inference tab
            # Auto-fill model path from training if available
            if not self.model_path_edit.text() and self.model_output_dir_edit.text():
                model_dir = self.model_output_dir_edit.text()
                model_path = os.path.join(model_dir, "best_model.pth")
                if os.path.exists(model_path):
                    self.model_path_edit.setText(model_path)
                else:
                    self.model_path_edit.setText(model_dir)

            # Auto-suggest output path based on input
            layer = self.inf_raster_layer_combo.currentLayer()
            if layer and not self.output_path_edit.text():
                source = layer.source()
                base, ext = os.path.splitext(source)
                self.output_path_edit.setText(f"{base}_segmentation.tif")

    def sync_architecture_to_inference(self, text):
        """Sync architecture selection to inference tab."""
        self.inf_architecture_combo.setCurrentText(text)

    def sync_encoder_to_inference(self, text):
        """Sync encoder selection to inference tab."""
        self.inf_encoder_combo.setCurrentText(text)

    def sync_channels_to_inference(self, value):
        """Sync channels to inference tab."""
        self.inf_num_channels_spin.setValue(value)

    def sync_classes_to_inference(self, value):
        """Sync classes to inference tab."""
        self.inf_num_classes_spin.setValue(value)

    def _on_checkpoint_path_changed(self, text):
        """Enable/disable fine-tuning checkboxes based on checkpoint path."""
        has_checkpoint = bool(text.strip())
        self.resume_training_check.setEnabled(has_checkpoint)
        self.freeze_encoder_check.setEnabled(has_checkpoint)
        if not has_checkpoint:
            self.resume_training_check.setChecked(False)
            self.freeze_encoder_check.setChecked(False)

    def log(self, message: str):
        """Add message to log."""
        self.log_text.append(message)
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    # Browse methods
    def browse_raster(self):
        """Choose the raster used for tile export."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Raster", "", "GeoTIFF (*.tif *.tiff);;All (*)"
        )
        if file_path:
            self.raster_path_edit.setText(file_path)

    def browse_vector(self):
        """Choose the vector labels used for tile export."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Vector", "", "GeoJSON (*.geojson);;Shapefile (*.shp);;All (*)"
        )
        if file_path:
            self.vector_path_edit.setText(file_path)

    def browse_tile_output(self):
        """Choose the tile export output directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if dir_path:
            self.tile_output_dir_edit.setText(dir_path)

    def browse_images_dir(self):
        """Choose the training images directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "Select Images Directory")
        if dir_path:
            self.images_dir_edit.setText(dir_path)

    def browse_labels_dir(self):
        """Choose the training labels directory or COCO JSON annotations file."""
        if self.input_format_combo.currentText() == "coco":
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select COCO Annotations File",
                "",
                "JSON Files (*.json);;All Files (*)",
            )
            if file_path:
                self.labels_dir_edit.setText(file_path)
        else:
            dir_path = QFileDialog.getExistingDirectory(self, "Select Labels Directory")
            if dir_path:
                self.labels_dir_edit.setText(dir_path)

    def browse_model_output(self):
        """Choose the model output directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if dir_path:
            self.model_output_dir_edit.setText(dir_path)

    def browse_checkpoint(self):
        """Choose an optional checkpoint model."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Pretrained Model",
            "",
            "PyTorch Model (*.pth *.pt);;All (*)",
        )
        if file_path:
            self.checkpoint_path_edit.setText(file_path)

    def browse_inf_raster(self):
        """Choose the raster used for inference."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Raster", "", "GeoTIFF (*.tif *.tiff);;All (*)"
        )
        if file_path:
            self.inf_raster_path_edit.setText(file_path)

    def browse_model(self):
        """Choose the trained model used for inference."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Model", "", "PyTorch Model (*.pth *.pt);;All (*)"
        )
        if file_path:
            self.model_path_edit.setText(file_path)

    def browse_output(self):
        """Choose the inference raster output path."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Output", "", "GeoTIFF (*.tif)"
        )
        if file_path:
            if not file_path.endswith(".tif"):
                file_path += ".tif"
            self.output_path_edit.setText(file_path)

    def browse_vector_output(self):
        """Choose the vectorization output path."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Vector", "", "GeoJSON (*.geojson);;Shapefile (*.shp)"
        )
        if file_path:
            self.vector_output_edit.setText(file_path)

    def on_vectorize_mode_changed(self, index):
        """Handle vectorize mode change between Regularize and Smooth."""
        is_smooth = index == 1  # 1 = Smooth mode

        # Toggle visibility of Regularize options
        self.epsilon_spin.setVisible(not is_smooth)
        self._epsilon_label.setVisible(not is_smooth)

        # Toggle visibility of Smooth options
        self.smooth_iterations_spin.setVisible(is_smooth)
        self._smooth_iterations_label.setVisible(is_smooth)

    def on_probability_check_toggled(self, checked):
        """Enable/disable probability path input based on checkbox."""
        self.probability_path_edit.setEnabled(checked)
        self.probability_browse_btn.setEnabled(checked)
        # Auto-generate probability path from output path
        if checked and not self.probability_path_edit.text():
            output_path = self.output_path_edit.text()
            if output_path:
                base, ext = os.path.splitext(output_path)
                self.probability_path_edit.setText(f"{base}_probability{ext}")

    def browse_probability(self):
        """Choose the optional probability-map output path."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Probability Map", "", "GeoTIFF (*.tif)"
        )
        if file_path:
            if not file_path.endswith(".tif"):
                file_path += ".tif"
            self.probability_path_edit.setText(file_path)

    # Export tiles
    def export_tiles(self):
        """Start exporting training tiles from the selected inputs."""
        raster_layer = self.raster_layer_combo.currentLayer()
        raster_path = (
            raster_layer.source()
            if raster_layer and not self.raster_path_edit.text()
            else self.raster_path_edit.text()
        )

        vector_layer = self.vector_layer_combo.currentLayer()
        vector_path = (
            vector_layer.source()
            if vector_layer and not self.vector_path_edit.text()
            else self.vector_path_edit.text()
        )

        output_dir = self.tile_output_dir_edit.text()

        if not raster_path or not vector_path or not output_dir:
            QMessageBox.warning(self, "Warning", "Please fill in all fields.")
            return

        self.export_tiles_btn.setEnabled(False)
        self.tile_progress.setRange(0, 0)
        export_format = self.tile_export_format_combo.currentText()
        self.log(f"Starting tile export in {export_format} format...")

        worker = TileExportWorker(
            raster_path,
            vector_path,
            output_dir,
            self.tile_size_spin.value(),
            self.stride_spin.value(),
            self.buffer_spin.value(),
            export_format,
        )
        self.tile_worker = worker
        worker.finished.connect(
            lambda out, w=worker: (
                self.on_tile_export_finished(out) if self.tile_worker is w else None
            )
        )
        worker.error.connect(
            lambda err, w=worker: (
                self.on_tile_export_error(err) if self.tile_worker is w else None
            )
        )
        worker.progress.connect(
            lambda msg, w=worker: self.log(msg) if self.tile_worker is w else None
        )
        self._monitor_worker(
            worker,
            "Semantic segmentation tile export",
            on_cancelled=lambda w=worker: self._on_tile_export_cancelled(w),
        )
        worker.start()

    def _on_tile_export_cancelled(self, worker):
        """Restore tile export controls after monitor cancellation stops."""
        if self.tile_worker is not worker:
            return
        self.tile_worker = None
        self.tile_progress.setRange(0, 100)
        self.tile_progress.setValue(0)
        self.export_tiles_btn.setEnabled(True)
        self.log("Tile export cancelled.")

    def on_tile_export_finished(self, output_dir: str):
        """Update the UI after training tiles are exported."""
        self.tile_progress.setRange(0, 100)
        self.tile_progress.setValue(100)
        self.export_tiles_btn.setEnabled(True)

        export_format = self.tile_export_format_combo.currentText()
        self.log(f"Tiles exported to: {output_dir} (format: {export_format})")

        # Auto-fill training tab
        self.images_dir_edit.setText(os.path.join(output_dir, "images"))
        self.labels_dir_edit.setText(os.path.join(output_dir, "labels"))

        # Auto-suggest model output directory
        parent_dir = os.path.dirname(output_dir)
        self.model_output_dir_edit.setText(os.path.join(parent_dir, "models"))

        # Switch to Train tab
        self.tab_widget.setCurrentIndex(1)

        QMessageBox.information(
            self,
            "Success",
            f"Tiles exported to:\n{output_dir}\n\n"
            f"Format: {export_format}\n\nSwitched to Train tab.",
        )

    def on_tile_export_error(self, error: str):
        """Display a tile export failure."""
        self.tile_progress.setRange(0, 100)
        self.tile_progress.setValue(0)
        self.export_tiles_btn.setEnabled(True)
        self.log(f"Error: {error}")
        QMessageBox.critical(self, "Error", f"Export failed:\n{error}")

    # Training
    def start_training(self):
        """Validate inputs and start model training."""
        images_dir = self.images_dir_edit.text()
        labels_dir = self.labels_dir_edit.text()
        output_dir = self.model_output_dir_edit.text()

        if not images_dir or not labels_dir or not output_dir:
            QMessageBox.warning(self, "Warning", "Please fill in all fields.")
            return

        input_format = self.input_format_combo.currentText()

        # Validate paths before launching subprocess
        if not os.path.isdir(images_dir):
            QMessageBox.warning(
                self,
                "Invalid Path",
                f"Images directory does not exist:\n{images_dir}\n\n"
                "Please check the path and try again.",
            )
            return

        try:
            os.listdir(images_dir)
        except PermissionError:
            QMessageBox.warning(
                self,
                "Permission Denied",
                f"Cannot read images directory:\n{images_dir}\n\n"
                "Please check file permissions. On Windows, try running "
                "QGIS as administrator or excluding the folder from "
                "antivirus scanning.",
            )
            return

        if input_format == "directory":
            if not os.path.isdir(labels_dir):
                QMessageBox.warning(
                    self,
                    "Invalid Path",
                    f"Labels directory does not exist:\n{labels_dir}\n\n"
                    "Please check the path and try again.",
                )
                return
            try:
                os.listdir(labels_dir)
            except PermissionError:
                QMessageBox.warning(
                    self,
                    "Permission Denied",
                    f"Cannot read labels directory:\n{labels_dir}\n\n"
                    "Please check file permissions. On Windows, try running "
                    "QGIS as administrator or excluding the folder from "
                    "antivirus scanning.",
                )
                return
        elif input_format == "coco":
            if not os.path.isfile(labels_dir):
                QMessageBox.warning(
                    self,
                    "Invalid Path",
                    f"COCO annotations file does not exist:\n{labels_dir}\n\n"
                    "For COCO format, the labels path should point to a JSON file.",
                )
                return
            try:
                with open(labels_dir, "rb") as f:
                    f.read(1)
            except PermissionError:
                QMessageBox.warning(
                    self,
                    "Permission Denied",
                    f"Cannot read COCO annotations file:\n{labels_dir}\n\n"
                    "Please check file permissions.",
                )
                return
        elif input_format == "yolo":
            yolo_imgs = os.path.join(images_dir, "images")
            yolo_lbls = os.path.join(images_dir, "labels")
            if not os.path.isdir(yolo_imgs) or not os.path.isdir(yolo_lbls):
                QMessageBox.warning(
                    self,
                    "Invalid Path",
                    f"YOLO format requires 'images/' and 'labels/' "
                    f"subdirectories in:\n{images_dir}\n\n"
                    "Please check the directory structure.",
                )
                return

        # Validate checkpoint path if provided
        checkpoint_path = self.checkpoint_path_edit.text().strip() or None
        if checkpoint_path and not os.path.isfile(checkpoint_path):
            QMessageBox.warning(
                self,
                "Invalid Path",
                f"Checkpoint file does not exist:\n{checkpoint_path}\n\n"
                "Please check the path and try again.",
            )
            return

        self.train_btn.setEnabled(False)
        num_epochs = self.epochs_spin.value()
        self.train_progress.setRange(0, num_epochs)
        self.train_progress.setValue(0)
        self.train_progress.setFormat("Epoch %v/%m")
        self.log(f"Starting training: {self.architecture_combo.currentText()}")
        self.log(f"  Encoder: {self.encoder_combo.currentText()}")
        self.log(f"  Epochs: {num_epochs}, Batch size: {self.batch_size_spin.value()}")
        if checkpoint_path:
            self.log(f"  Fine-tuning from: {checkpoint_path}")
            if self.freeze_encoder_check.isChecked():
                self.log("  Encoder: frozen")
            if self.resume_training_check.isChecked():
                self.log("  Resuming training state")

        worker = TrainingWorker(
            images_dir,
            labels_dir,
            output_dir,
            self.architecture_combo.currentText(),
            self.encoder_combo.currentText(),
            self.encoder_weights_combo.currentText(),
            self.num_channels_spin.value(),
            self.num_classes_spin.value(),
            self.batch_size_spin.value(),
            num_epochs,
            self.learning_rate_spin.value(),
            self.val_split_spin.value(),
            self.input_format_combo.currentText(),
            self.plot_curves_check.isChecked(),
            checkpoint_path,
            self.resume_training_check.isChecked(),
            self.freeze_encoder_check.isChecked(),
        )
        self.train_worker = worker
        worker.finished.connect(
            lambda path, w=worker: (
                self.on_training_finished(path) if self.train_worker is w else None
            )
        )
        worker.error.connect(
            lambda err, w=worker: (
                self.on_training_error(err) if self.train_worker is w else None
            )
        )
        worker.progress.connect(
            lambda msg, w=worker: self.log(msg) if self.train_worker is w else None
        )
        worker.epoch_progress.connect(
            lambda cur, tot, met, w=worker: (
                self.on_epoch_progress(cur, tot, met)
                if self.train_worker is w
                else None
            )
        )
        self._monitor_worker(
            worker,
            "Semantic segmentation model training",
            progress_signal=worker.progress,
            epoch_progress_signal=worker.epoch_progress,
            on_cancelled=lambda w=worker: self._on_training_cancelled(w),
        )
        worker.start()

    def _on_training_cancelled(self, worker):
        """Restore training controls after monitor cancellation stops."""
        if self.train_worker is not worker:
            return
        self.train_worker = None
        self.train_progress.setRange(0, 100)
        self.train_progress.setValue(0)
        self.train_progress.setFormat("Cancelled")
        self.train_btn.setEnabled(True)
        self.log("Training cancelled.")

    def on_epoch_progress(self, current_epoch: int, total_epochs: int, metrics: str):
        """Handle epoch progress updates."""
        self.train_progress.setValue(current_epoch)
        self.log(f"Epoch {current_epoch}/{total_epochs}: {metrics}")

    def on_training_finished(self, model_path: str):
        """Update the UI after model training completes."""
        self.train_progress.setValue(self.train_progress.maximum())
        self.train_progress.setFormat("Complete")
        self.train_btn.setEnabled(True)

        self.log("=" * 40)
        self.log("Training Complete!")

        # Read and display training summary
        output_dir = os.path.dirname(model_path)
        summary_path = os.path.join(output_dir, "training_summary.txt")
        if os.path.exists(summary_path):
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    summary = f.read()
                self.log("-" * 40)
                for line in summary.strip().split("\n"):
                    self.log(line)
                self.log("-" * 40)
            except Exception:
                pass

        self.log(f"Model saved to: {model_path}")

        # Check for training curves plot
        if self.plot_curves_check.isChecked():
            curves_path = os.path.join(output_dir, "training_curves.png")
            if os.path.exists(curves_path):
                self.log(f"Training curves saved to: {curves_path}")

        self.log("=" * 40)

        # Auto-fill inference tab
        self.model_path_edit.setText(model_path)

        # Sync model settings to inference tab
        self.inf_architecture_combo.setCurrentText(
            self.architecture_combo.currentText()
        )
        self.inf_encoder_combo.setCurrentText(self.encoder_combo.currentText())
        self.inf_num_channels_spin.setValue(self.num_channels_spin.value())
        self.inf_num_classes_spin.setValue(self.num_classes_spin.value())

        # Switch to Inference tab
        self.tab_widget.setCurrentIndex(2)

        QMessageBox.information(
            self,
            "Success",
            f"Model saved to:\n{model_path}\n\nSwitched to Inference tab.",
        )

    def on_training_error(self, error: str):
        """Display a model training failure."""
        self.train_progress.setRange(0, 100)
        self.train_progress.setValue(0)
        self.train_progress.setFormat("")
        self.train_btn.setEnabled(True)
        self.log(f"Training error: {error}")
        QMessageBox.critical(self, "Error", f"Training failed:\n{error}")

    # Inference
    def run_inference(self):
        """Validate inputs and start segmentation inference."""
        layer = self.inf_raster_layer_combo.currentLayer()
        input_path = (
            layer.source()
            if layer and not self.inf_raster_path_edit.text()
            else self.inf_raster_path_edit.text()
        )

        model_path = self.model_path_edit.text()
        output_path = self.output_path_edit.text()

        if not input_path or not model_path or not output_path:
            QMessageBox.warning(self, "Warning", "Please fill in all fields.")
            return

        inference_bbox, inference_bbox_crs, range_error = (
            self._validated_inference_bbox(input_path)
        )
        if range_error:
            QMessageBox.warning(self, "Warning", range_error)
            return

        self.run_inference_btn.setEnabled(False)
        self.inference_progress.setRange(0, 0)
        if inference_bbox is not None:
            self.log("Starting inference on selected range...")
        else:
            self.log("Starting inference...")

        threshold = (
            self.threshold_spin.value() if self.threshold_check.isChecked() else None
        )

        probability_path = None
        if self.save_probability_check.isChecked():
            probability_path = self.probability_path_edit.text()
            if not probability_path:
                # Auto-generate from output path
                base, ext = os.path.splitext(output_path)
                probability_path = f"{base}_probability{ext}"
                self.probability_path_edit.setText(probability_path)

        worker = InferenceWorker(
            input_path,
            output_path,
            model_path,
            self.inf_architecture_combo.currentText(),
            self.inf_encoder_combo.currentText(),
            self.inf_num_channels_spin.value(),
            self.inf_num_classes_spin.value(),
            self.window_size_spin.value(),
            self.overlap_spin.value(),
            self.inf_batch_size_spin.value(),
            probability_path=probability_path,
            probability_threshold=threshold,
            inference_bbox=inference_bbox,
            inference_bbox_crs=inference_bbox_crs,
        )
        self.inference_worker = worker
        worker.finished.connect(
            lambda path, w=worker: (
                self.on_inference_finished(path) if self.inference_worker is w else None
            )
        )
        worker.error.connect(
            lambda err, w=worker: (
                self.on_inference_error(err) if self.inference_worker is w else None
            )
        )
        worker.progress.connect(
            lambda msg, w=worker: self.log(msg) if self.inference_worker is w else None
        )
        self._monitor_worker(
            worker,
            "Semantic segmentation inference",
            on_cancelled=lambda w=worker: self._on_inference_cancelled(w),
        )
        worker.start()

    def _on_inference_cancelled(self, worker):
        """Restore inference controls after monitor cancellation stops."""
        if self.inference_worker is not worker:
            return
        self.inference_worker = None
        self.inference_progress.setRange(0, 100)
        self.inference_progress.setValue(0)
        self.run_inference_btn.setEnabled(True)
        self.log("Inference cancelled.")

    def on_inference_finished(self, output_path: str):
        """Update the UI after inference completes."""
        self.inference_progress.setRange(0, 100)
        self.inference_progress.setValue(100)
        self.run_inference_btn.setEnabled(True)
        self.vectorize_btn.setEnabled(True)
        self.last_output_path = output_path

        self.log(f"Inference complete: {output_path}")

        # Log probability path if saved
        if self.save_probability_check.isChecked():
            prob_path = self.probability_path_edit.text()
            if prob_path and os.path.exists(prob_path):
                self.log(f"Probability map saved: {prob_path}")

        if self.add_to_map_check.isChecked():
            layer = QgsRasterLayer(output_path, "Semantic Segmentation Result")
            if layer.isValid():
                QgsProject.instance().addMapLayer(layer)
                self.iface.mapCanvas().refresh()

        message = f"Output saved to:\n{output_path}"
        if self.save_probability_check.isChecked():
            prob_path = self.probability_path_edit.text()
            message += f"\n\nProbability map:\n{prob_path}"

        QMessageBox.information(self, "Success", message)

    def on_inference_error(self, error: str):
        """Display an inference failure."""
        self.inference_progress.setRange(0, 100)
        self.inference_progress.setValue(0)
        self.run_inference_btn.setEnabled(True)
        self.log(f"Inference error: {error}")
        QMessageBox.critical(self, "Error", f"Inference failed:\n{error}")

    # Vectorize
    def vectorize_mask(self):
        """Start vectorization or smoothing for the latest mask."""
        mask_path = self.last_output_path or self.output_path_edit.text()
        vector_output = self.vector_output_edit.text()

        if not mask_path or not os.path.exists(mask_path):
            QMessageBox.warning(self, "Warning", "Please run inference first.")
            return

        if not vector_output:
            base, _ = os.path.splitext(mask_path)
            vector_output = f"{base}_vector.geojson"
            self.vector_output_edit.setText(vector_output)

        self.vectorize_btn.setEnabled(False)
        self.inference_progress.setRange(0, 0)

        min_area = (
            self.min_area_spin.value() if self.min_area_spin.value() > 0 else None
        )

        # Check vectorize mode: 0 = Regularize, 1 = Smooth
        is_smooth_mode = self.vectorize_mode_combo.currentIndex() == 1

        if is_smooth_mode:
            self.log("Smoothing vector (for natural features)...")
            worker = SmoothVectorWorker(
                mask_path,
                vector_output,
                smooth_iterations=self.smooth_iterations_spin.value(),
                min_area=min_area,
            )
            self.smooth_worker = worker
            worker.finished.connect(
                lambda path, w=worker: (
                    self.on_vectorize_finished(path)
                    if self.smooth_worker is w
                    else None
                )
            )
            worker.error.connect(
                lambda err, w=worker: (
                    self.on_vectorize_error(err) if self.smooth_worker is w else None
                )
            )
            worker.progress.connect(
                lambda msg, w=worker: self.log(msg) if self.smooth_worker is w else None
            )
            self._monitor_worker(
                worker,
                "Smooth segmentation vectors",
                on_cancelled=lambda w=worker: self._on_vectorize_cancelled(
                    w, "smooth_worker"
                ),
            )
            worker.start()
        else:
            self.log("Regularizing vector (for buildings)...")
            worker = VectorizeWorker(
                mask_path,
                vector_output,
                self.epsilon_spin.value(),
                min_area,
            )
            self.vectorize_worker = worker
            worker.finished.connect(
                lambda path, w=worker: (
                    self.on_vectorize_finished(path)
                    if self.vectorize_worker is w
                    else None
                )
            )
            worker.error.connect(
                lambda err, w=worker: (
                    self.on_vectorize_error(err) if self.vectorize_worker is w else None
                )
            )
            worker.progress.connect(
                lambda msg, w=worker: (
                    self.log(msg) if self.vectorize_worker is w else None
                )
            )
            self._monitor_worker(
                worker,
                "Vectorize segmentation mask",
                on_cancelled=lambda w=worker: self._on_vectorize_cancelled(
                    w, "vectorize_worker"
                ),
            )
            worker.start()

    def _on_vectorize_cancelled(self, worker, attr_name: str):
        """Restore vectorization controls after monitor cancellation stops."""
        if getattr(self, attr_name, None) is not worker:
            return
        setattr(self, attr_name, None)
        self.inference_progress.setRange(0, 100)
        self.inference_progress.setValue(0)
        self.vectorize_btn.setEnabled(True)
        self.log("Vectorization cancelled.")

    def on_vectorize_finished(self, output_path: str):
        """Update the UI after vectorization completes."""
        self.inference_progress.setRange(0, 100)
        self.inference_progress.setValue(100)
        self.vectorize_btn.setEnabled(True)

        self.log(f"Vectorized: {output_path}")

        if self.add_to_map_check.isChecked():
            layer = QgsVectorLayer(output_path, "Vectorized Result", "ogr")
            if layer.isValid():
                QgsProject.instance().addMapLayer(layer)
                self.iface.mapCanvas().refresh()

        QMessageBox.information(self, "Success", f"Saved to:\n{output_path}")

    def on_vectorize_error(self, error: str):
        """Display a vectorization failure."""
        self.inference_progress.setRange(0, 100)
        self.inference_progress.setValue(0)
        self.vectorize_btn.setEnabled(True)
        self.log(f"Vectorize error: {error}")
        QMessageBox.critical(self, "Error", f"Vectorization failed:\n{error}")

    def cleanup(self):
        """Cooperatively stop running workers and update monitor tasks."""
        for attr in (
            "train_worker",
            "tile_worker",
            "inference_worker",
            "vectorize_worker",
            "smooth_worker",
        ):
            worker = getattr(self, attr, None)
            setattr(self, attr, None)
            if worker is not None:
                for sig_name in (
                    "finished",
                    "error",
                    "exception",
                    "progress",
                    "epoch_progress",
                ):
                    sig = getattr(worker, sig_name, None)
                    if sig is not None:
                        try:
                            sig.disconnect()
                        except (TypeError, RuntimeError):
                            pass
            was_running = worker is not None and worker.isRunning()
            if was_running:
                if hasattr(worker, "cancel"):
                    worker.cancel()
                if not worker.wait(5000):
                    _keep_thread_alive(worker)
            self._cancel_monitored_worker(worker, was_running)

        if hasattr(self, "train_btn"):
            self.train_btn.setEnabled(True)
        if hasattr(self, "train_progress"):
            self.train_progress.setRange(0, 100)
            self.train_progress.setValue(0)
            self.train_progress.setFormat("")
        if hasattr(self, "export_tiles_btn"):
            self.export_tiles_btn.setEnabled(True)
        if hasattr(self, "tile_progress"):
            self.tile_progress.setRange(0, 100)
            self.tile_progress.setValue(0)
        if hasattr(self, "run_inference_btn"):
            self.run_inference_btn.setEnabled(True)
        if hasattr(self, "vectorize_btn"):
            self.vectorize_btn.setEnabled(bool(getattr(self, "last_output_path", None)))
        if hasattr(self, "inference_progress"):
            self.inference_progress.setRange(0, 100)
            self.inference_progress.setValue(0)

    def closeEvent(self, event):
        """Handle widget close event."""
        self.cleanup()
        event.accept()

    def _cancel_monitored_worker(self, worker, was_running=None):
        """Cancel a worker task only when it stopped before completion."""
        if worker is None:
            return
        task_id = getattr(worker, "_processing_monitor_task_id", None)
        if not task_id:
            return
        if was_running is None:
            is_running = getattr(worker, "isRunning", lambda: False)
            was_running = is_running()
        is_finished = getattr(worker, "isFinished", lambda: False)
        if was_running or not is_finished():
            self._processing_monitor.cancel(task_id)
