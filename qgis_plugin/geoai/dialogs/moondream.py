"""
Moondream Dock Widget for GeoAI Plugin

This dock widget provides an interactive interface for using the Moondream
vision-language model for geospatial image analysis in QGIS.
"""

import os
import shutil
import tempfile
import threading

from qgis.PyQt.QtCore import Qt, QThread, pyqtSignal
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
    QCheckBox,
    QColorDialog,
    QScrollArea,
)
from qgis.PyQt.QtGui import QColor

from qgis.core import (
    QgsProject,
    QgsVectorFileWriter,
    QgsVectorLayer,
)
from qgis.gui import QgsMapLayerComboBox
from qgis.core import QgsMapLayerProxyModel

from ..core.processing_monitor import get_processing_monitor
from .processing_monitor import cancel_monitored_worker, monitor_qthread_worker

_LIVE_THREADS = set()


def _keep_thread_alive(thread: QThread) -> None:
    """Detach a running QThread and hold a reference until it exits."""
    for sig_name in ("finished", "error", "progress"):
        sig = getattr(thread, sig_name, None)
        if sig is not None:
            try:
                sig.disconnect()
            except (TypeError, RuntimeError):
                pass

    def _drop(*_args):
        _LIVE_THREADS.discard(thread)

    _LIVE_THREADS.add(thread)
    if isinstance(thread, QThread):
        QThread.finished.__get__(thread, QThread).connect(_drop)
    else:
        for sig_name in ("finished", "error"):
            sig = getattr(thread, sig_name, None)
            if sig is not None:
                sig.connect(_drop)
    if not thread.isRunning():
        _LIVE_THREADS.discard(thread)


def _retire_client_in_background(client, wait_worker=None) -> None:
    """Close a superseded or busy Moondream client off the Qt GUI thread."""

    def _close():
        if wait_worker is not None:
            try:
                wait_worker.wait()
            except Exception:
                pass
        try:
            client.close()
        except Exception:
            pass

    threading.Thread(target=_close, daemon=True).start()


class ModelLoadWorker(QThread):
    """Worker thread for loading Moondream model."""

    finished = pyqtSignal(object)  # Emits the loaded model
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, model_name: str, device: str = None):
        super().__init__()
        self.model_name = model_name
        self.device = device
        self._client = None
        self._abort_lock = threading.Lock()
        self._aborted = False

    def abort(self):
        """Record cancellation and abort subprocess initialization without locking."""
        with self._abort_lock:
            self._aborted = True
            client = self._client
        if client is not None and hasattr(client, "abort"):
            try:
                client.abort()
            except Exception:
                pass

    def _is_aborted(self) -> bool:
        with self._abort_lock:
            return self._aborted

    def run(self):
        """Load the Moondream model in background."""
        try:
            if self._is_aborted():
                return
            self.progress.emit("Starting worker subprocess...")

            from ..core.moondream_subprocess import MoondreamSubprocessClient

            moondream = MoondreamSubprocessClient(
                model_name=self.model_name, device=self.device
            )
            with self._abort_lock:
                if self._aborted:
                    return
                self._client = moondream
            self.progress.emit(f"Loading {self.model_name.split('/')[-1]} in worker...")
            moondream.initialize()

            if self._is_aborted():
                try:
                    moondream.close()
                except Exception:
                    pass
                return
            self.finished.emit(moondream)

        except Exception as e:
            if self._is_aborted():
                client = self._client
                if client is not None and hasattr(client, "close"):
                    try:
                        client.close()
                    except Exception:
                        pass
                return
            self.error.emit(str(e))


class MoondreamWorker(QThread):
    """Worker thread for running Moondream operations."""

    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(
        self,
        moondream,
        mode: str,
        source_path: str,
        prompt: str = "",
        caption_length: str = "normal",
    ):
        super().__init__()
        self.moondream = moondream
        self.mode = mode
        self.source_path = source_path
        self.prompt = prompt
        self.caption_length = caption_length
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation and abort the subprocess client."""
        self._cancel_event.set()
        if self.moondream is not None and hasattr(self.moondream, "abort"):
            try:
                self.moondream.abort()
            except Exception:
                pass

    def run(self):
        """Execute the Moondream operation."""
        try:
            if self._cancel_event.is_set():
                return
            if self.mode == "Caption":
                self.progress.emit(f"Generating {self.caption_length} caption...")
                result = self.moondream.caption(
                    self.source_path,
                    length=self.caption_length,
                    stream=False,
                )
                if not self._cancel_event.is_set():
                    self.finished.emit({"type": "caption", "result": result})

            elif self.mode == "Query":
                self.progress.emit(f"Processing query: {self.prompt}")
                result = self.moondream.query(
                    self.prompt,
                    source=self.source_path,
                    stream=False,
                )
                if not self._cancel_event.is_set():
                    self.finished.emit(
                        {"type": "query", "result": result, "question": self.prompt}
                    )

            elif self.mode == "Detect":
                self.progress.emit(f"Detecting: {self.prompt}")
                result = self.moondream.detect(
                    self.source_path,
                    self.prompt,
                )
                if not self._cancel_event.is_set():
                    self.finished.emit(
                        {
                            "type": "detect",
                            "result": result,
                            "object_type": self.prompt,
                        }
                    )

            elif self.mode == "Point":
                self.progress.emit(f"Locating: {self.prompt}")
                result = self.moondream.point(
                    self.source_path,
                    self.prompt,
                )
                if not self._cancel_event.is_set():
                    self.finished.emit(
                        {
                            "type": "point",
                            "result": result,
                            "description": self.prompt,
                        }
                    )

        except Exception as e:
            if not self._cancel_event.is_set():
                self.error.emit(str(e))


class MoondreamDockWidget(QDockWidget):
    """Dockable widget for Moondream vision-language model interaction."""

    def __init__(self, iface, parent=None):
        """Initialize the Moondream dock widget.

        Args:
            iface: QGIS interface instance.
            parent: Parent widget.
        """
        super().__init__("GeoAI - Moondream", parent)
        self.iface = iface
        self.moondream = None
        self.current_image_path = None
        self.last_result = None
        self.worker = None
        self.model_load_worker = None
        self._processing_monitor = get_processing_monitor()

        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.setup_ui()
        self.connect_signals()

    def setup_ui(self):
        """Set up the user interface."""
        # Main widget with scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        main_widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # Consistent height for all input elements (24px)
        self.input_height = 24
        combo_style = f"QComboBox {{ min-height: {self.input_height}px; max-height: {self.input_height}px; }}"
        line_style = f"QLineEdit {{ min-height: {self.input_height}px; max-height: {self.input_height}px; }}"
        btn_style = f"QPushButton {{ min-height: {self.input_height}px; max-height: {self.input_height}px; }}"
        spin_style = f"QSpinBox, QDoubleSpinBox {{ min-height: {self.input_height}px; max-height: {self.input_height}px; }}"

        # Model Settings Group
        model_group = QGroupBox("Model Settings")
        model_layout = QFormLayout()
        model_layout.setSpacing(5)

        self.model_combo = QComboBox()
        self.model_combo.setStyleSheet(combo_style)
        self.model_combo.addItems(
            [
                "vikhyatk/moondream2",
                "moondream/moondream3-preview",
            ]
        )
        model_layout.addRow("Model:", self.model_combo)

        self.device_combo = QComboBox()
        self.device_combo.setStyleSheet(combo_style)
        self.device_combo.addItems(["Auto", "cuda", "cpu", "mps"])
        self.device_combo.setToolTip(
            'Device to run the model on. "Auto" will select CUDA if available, otherwise CPU.'
        )
        model_layout.addRow("Device:", self.device_combo)

        self.load_model_btn = QPushButton("Load Model")
        self.load_model_btn.setStyleSheet(btn_style)
        model_layout.addRow("", self.load_model_btn)

        self.model_status = QLabel("Model not loaded")
        self.model_status.setStyleSheet("color: gray;")
        self.model_status.setWordWrap(True)
        model_layout.addRow("Status:", self.model_status)

        model_group.setLayout(model_layout)
        layout.addWidget(model_group)

        # Image Input Group
        image_group = QGroupBox("Image Input")
        image_layout = QVBoxLayout()
        image_layout.setSpacing(5)

        # Layer selection
        layer_layout = QHBoxLayout()
        layer_layout.addWidget(QLabel("Layer:"))
        self.layer_combo = QgsMapLayerComboBox()
        self.layer_combo.setFilters(QgsMapLayerProxyModel.RasterLayer)
        self.layer_combo.setFixedHeight(self.input_height)
        layer_layout.addWidget(self.layer_combo)
        image_layout.addLayout(layer_layout)

        # Or file input
        file_layout = QHBoxLayout()
        self.image_path_edit = QLineEdit()
        self.image_path_edit.setPlaceholderText("Or path to image file...")
        self.image_path_edit.setStyleSheet(line_style)
        file_layout.addWidget(self.image_path_edit)
        self.browse_btn = QPushButton("...")
        self.browse_btn.setFixedSize(30, self.input_height)
        file_layout.addWidget(self.browse_btn)
        image_layout.addLayout(file_layout)

        self.load_image_btn = QPushButton("Load Image")
        self.load_image_btn.setStyleSheet(btn_style)
        image_layout.addWidget(self.load_image_btn)

        self.image_status = QLabel("No image loaded")
        self.image_status.setStyleSheet("color: gray;")
        self.image_status.setWordWrap(True)
        image_layout.addWidget(self.image_status)

        image_group.setLayout(image_layout)
        layout.addWidget(image_group)

        # Analysis Settings Group
        analysis_group = QGroupBox("Analysis")
        analysis_layout = QFormLayout()
        analysis_layout.setSpacing(5)

        self.mode_combo = QComboBox()
        self.mode_combo.setStyleSheet(combo_style)
        self.mode_combo.addItems(["Caption", "Query", "Detect", "Point"])
        analysis_layout.addRow("Mode:", self.mode_combo)

        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("Enter prompt...")
        self.prompt_edit.setStyleSheet(line_style)
        analysis_layout.addRow("Prompt:", self.prompt_edit)

        self.caption_length_combo = QComboBox()
        self.caption_length_combo.setStyleSheet(combo_style)
        self.caption_length_combo.addItems(["short", "normal", "long"])
        self.caption_length_combo.setCurrentText("normal")
        analysis_layout.addRow("Length:", self.caption_length_combo)

        analysis_group.setLayout(analysis_layout)
        layout.addWidget(analysis_group)

        # Output Settings Group
        output_group = QGroupBox("Output")
        output_layout = QFormLayout()
        output_layout.setSpacing(5)

        # Color picker
        color_layout = QHBoxLayout()
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(25, 25)
        self.result_color = QColor(255, 0, 0)
        self.color_btn.setStyleSheet(f"background-color: {self.result_color.name()};")
        color_layout.addWidget(self.color_btn)
        color_layout.addWidget(QLabel("Result Color"))
        color_layout.addStretch()
        output_layout.addRow("", color_layout)

        self.add_to_map_check = QCheckBox("Add results to map")
        self.add_to_map_check.setChecked(True)
        output_layout.addRow("", self.add_to_map_check)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group)

        # Export Training Data Group
        export_group = QGroupBox("Export Training Data")
        export_layout = QFormLayout()
        export_layout.setSpacing(5)

        # Export format
        self.export_format_combo = QComboBox()
        self.export_format_combo.setStyleSheet(combo_style)
        self.export_format_combo.addItems(["PASCAL_VOC", "COCO", "YOLO"])
        self.export_format_combo.setToolTip(
            "Export format for training data:\n"
            "- PASCAL_VOC: XML annotation files\n"
            "- COCO: JSON annotation file\n"
            "- YOLO: Text files with normalized coordinates"
        )
        export_layout.addRow("Format:", self.export_format_combo)

        # Tile size
        from qgis.PyQt.QtWidgets import QSpinBox

        self.export_tile_size_spin = QSpinBox()
        self.export_tile_size_spin.setRange(64, 2048)
        self.export_tile_size_spin.setValue(512)
        self.export_tile_size_spin.setSingleStep(64)
        export_layout.addRow("Tile Size:", self.export_tile_size_spin)

        # Output directory
        export_dir_layout = QHBoxLayout()
        self.export_dir_edit = QLineEdit()
        self.export_dir_edit.setPlaceholderText("Output directory...")
        self.export_dir_edit.setStyleSheet(line_style)
        export_dir_layout.addWidget(self.export_dir_edit)
        self.export_dir_browse_btn = QPushButton("...")
        self.export_dir_browse_btn.setFixedSize(30, self.input_height)
        export_dir_layout.addWidget(self.export_dir_browse_btn)
        export_layout.addRow("Output:", export_dir_layout)

        # Export button
        self.export_btn = QPushButton("Export Tiles")
        self.export_btn.setEnabled(False)
        self.export_btn.setStyleSheet(btn_style)
        self.export_btn.setToolTip(
            "Export image tiles with detection annotations.\n"
            "Requires: loaded image and detection results."
        )
        export_layout.addRow("", self.export_btn)

        export_group.setLayout(export_layout)
        layout.addWidget(export_group)

        # Buttons
        btn_layout = QHBoxLayout()
        self.run_btn = QPushButton("Run")
        self.run_btn.setEnabled(False)
        self.run_btn.setStyleSheet(btn_style)
        btn_layout.addWidget(self.run_btn)

        self.save_btn = QPushButton("Save")
        self.save_btn.setEnabled(False)
        self.save_btn.setStyleSheet(btn_style)
        btn_layout.addWidget(self.save_btn)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setStyleSheet(btn_style)
        btn_layout.addWidget(self.reset_btn)
        layout.addLayout(btn_layout)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("")
        self.progress_bar.setMaximumHeight(20)
        layout.addWidget(self.progress_bar)

        # Results
        results_group = QGroupBox("Results")
        results_layout = QVBoxLayout()
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setMinimumHeight(100)
        self.results_text.setMaximumHeight(200)
        results_layout.addWidget(self.results_text)
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)

        layout.addStretch()

        main_widget.setLayout(layout)
        scroll.setWidget(main_widget)
        self.setWidget(scroll)

        # Set minimum width
        self.setMinimumWidth(320)

        # Initial UI state
        self.update_ui_for_mode()

    def connect_signals(self):
        """Connect widget signals to slots."""
        self.load_model_btn.clicked.connect(self.load_model)
        self.browse_btn.clicked.connect(self.browse_image)
        self.load_image_btn.clicked.connect(self.load_image)
        self.mode_combo.currentTextChanged.connect(self.update_ui_for_mode)
        self.color_btn.clicked.connect(self.pick_color)
        self.run_btn.clicked.connect(self.run_analysis)
        self.save_btn.clicked.connect(self.save_results)
        self.reset_btn.clicked.connect(self.reset)
        self.layer_combo.layerChanged.connect(self.on_layer_changed)
        self.export_dir_browse_btn.clicked.connect(self.browse_export_dir)
        self.export_btn.clicked.connect(self.export_training_data)

    def update_ui_for_mode(self):
        """Update UI elements based on selected mode."""
        mode = self.mode_combo.currentText()

        if mode == "Caption":
            self.prompt_edit.setEnabled(False)
            self.prompt_edit.setPlaceholderText("Not needed for caption mode")
            self.caption_length_combo.setEnabled(True)
        elif mode == "Query":
            self.prompt_edit.setEnabled(True)
            self.prompt_edit.setPlaceholderText("Ask a question about the image...")
            self.caption_length_combo.setEnabled(False)
        elif mode == "Detect":
            self.prompt_edit.setEnabled(True)
            self.prompt_edit.setPlaceholderText("Object type (e.g., building, car)...")
            self.caption_length_combo.setEnabled(False)
        elif mode == "Point":
            self.prompt_edit.setEnabled(True)
            self.prompt_edit.setPlaceholderText("Object description to locate...")
            self.caption_length_combo.setEnabled(False)

    def load_model(self):
        """Load the Moondream model asynchronously."""
        self.model_status.setText("Loading model...")
        self.model_status.setStyleSheet("color: orange;")
        self.progress_bar.setRange(0, 0)  # Indeterminate mode (spinning)
        self.load_model_btn.setEnabled(False)

        model_name = self.model_combo.currentText()
        device = self.device_combo.currentText()
        if device == "Auto":
            device = None

        # Abort any previous in-flight model load before starting a new one
        prev_loader = getattr(self, "model_load_worker", None)
        if prev_loader is not None:
            self.model_load_worker = None
            if hasattr(prev_loader, "abort"):
                try:
                    prev_loader.abort()
                except Exception:
                    pass
            try:
                if prev_loader.isRunning():
                    _keep_thread_alive(prev_loader)
            except RuntimeError:
                pass

        # Create and start the model loading worker thread
        worker = ModelLoadWorker(model_name, device)
        self.model_load_worker = worker

        def _on_loaded(loaded_client, w=worker):
            if getattr(self, "model_load_worker", None) is not w:
                if hasattr(loaded_client, "close") and callable(
                    getattr(loaded_client, "close")
                ):
                    _retire_client_in_background(loaded_client)
                return
            self.model_load_worker = None
            self.on_model_loaded(loaded_client)

        def _on_error(err, w=worker):
            if getattr(self, "model_load_worker", None) is not w:
                return
            self.model_load_worker = None
            self.on_model_load_error(err)

        def _on_progress(msg, w=worker):
            if getattr(self, "model_load_worker", None) is not w:
                return
            self.on_model_load_progress(msg)

        worker.finished.connect(_on_loaded)
        worker.error.connect(_on_error)
        worker.progress.connect(_on_progress)
        monitor_qthread_worker(
            self,
            worker,
            f"Moondream load model ({model_name})",
            prefix="moondream",
            monitor=self._processing_monitor,
            cancel_callback=getattr(worker, "abort", None),
            on_cancelled=lambda w=worker: self._on_model_load_cancelled(w),
        )
        worker.start()

    def _on_model_load_cancelled(self, worker):
        """Restore model loading UI after monitor cancellation stops."""
        if getattr(self, "model_load_worker", None) is not worker:
            return
        self.model_load_worker = None
        self.model_status.setText("Model load cancelled")
        self.model_status.setStyleSheet("color: gray;")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Cancelled")
        self.load_model_btn.setEnabled(True)

    def on_model_load_progress(self, message: str):
        """Handle model loading progress updates."""
        self.progress_bar.setFormat(message)

    def on_model_loaded(self, moondream):
        """Handle successful model loading."""
        old_client = self.moondream
        if (
            old_client is not None
            and old_client is not moondream
            and hasattr(old_client, "close")
        ):
            active_worker = getattr(self, "worker", None)
            if active_worker is not None and active_worker.isRunning():
                _retire_client_in_background(old_client, wait_worker=active_worker)
            else:
                try:
                    old_client.close()
                except Exception:
                    pass
        self.moondream = moondream
        model_name = self.model_combo.currentText()

        self.model_status.setText(f"Loaded (worker): {model_name.split('/')[-1]}")
        self.model_status.setStyleSheet("color: green;")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("Model loaded")
        self.load_model_btn.setEnabled(True)

        if self.current_image_path:
            self.run_btn.setEnabled(True)

    def on_model_load_error(self, error_message: str):
        """Handle model loading error."""
        self.model_status.setText(f"Error: {error_message[:40]}...")
        self.model_status.setStyleSheet("color: red;")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Error")
        self.load_model_btn.setEnabled(True)
        QMessageBox.critical(self, "Error", f"Failed to load model:\n{error_message}")

    def browse_image(self):
        """Open file dialog to browse for an image."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "",
            "Image Files (*.tif *.tiff *.png *.jpg *.jpeg);;All Files (*)",
        )
        if file_path:
            self.image_path_edit.setText(file_path)

    def on_layer_changed(self, layer):
        """Handle layer selection change."""
        if layer:
            self.image_path_edit.clear()

    def load_image(self):
        """Load the selected image."""
        try:
            layer = self.layer_combo.currentLayer()
            if layer and not self.image_path_edit.text():
                source = layer.source()
            else:
                source = self.image_path_edit.text()

            if not source:
                QMessageBox.warning(
                    self, "Warning", "Please select a layer or specify an image file."
                )
                return

            if not os.path.exists(source):
                QMessageBox.warning(self, "Warning", f"File not found: {source}")
                return

            self.current_image_path = source

            if self.moondream:
                self.moondream.load_image(source)
                self.run_btn.setEnabled(True)

            self.image_status.setText(f"Loaded: {os.path.basename(source)}")
            self.image_status.setStyleSheet("color: green;")

        except Exception as e:
            self.image_status.setText(f"Error: {str(e)[:40]}...")
            self.image_status.setStyleSheet("color: red;")
            QMessageBox.critical(self, "Error", f"Failed to load image:\n{str(e)}")

    def pick_color(self):
        """Open color picker dialog."""
        color = QColorDialog.getColor(self.result_color, self, "Select Color")
        if color.isValid():
            self.result_color = color
            self.color_btn.setStyleSheet(f"background-color: {color.name()};")

    def run_analysis(self):
        """Run the Moondream analysis."""
        if not self.moondream:
            QMessageBox.warning(self, "Warning", "Please load the model first.")
            return

        if not self.current_image_path:
            QMessageBox.warning(self, "Warning", "Please load an image first.")
            return

        mode = self.mode_combo.currentText()
        prompt = self.prompt_edit.text()

        if mode in ["Query", "Detect", "Point"] and not prompt:
            QMessageBox.warning(self, "Warning", "Please enter a prompt.")
            return

        self.run_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.results_text.clear()

        self.worker = MoondreamWorker(
            self.moondream,
            mode,
            self.current_image_path,
            prompt,
            self.caption_length_combo.currentText(),
        )
        self.worker.finished.connect(self.on_analysis_finished)
        self.worker.error.connect(self.on_analysis_error)
        self.worker.progress.connect(self.on_analysis_progress)
        analysis_worker = self.worker
        aborted_client = self.moondream
        monitor_qthread_worker(
            self,
            analysis_worker,
            f"Moondream {mode.lower()}",
            prefix="moondream",
            monitor=self._processing_monitor,
            cancel_callback=(
                analysis_worker.cancel
                if aborted_client is not None and hasattr(aborted_client, "abort")
                else None
            ),
            on_cancelled=lambda w=analysis_worker, c=aborted_client: (
                self._on_analysis_cancelled(w, c)
            ),
        )
        analysis_worker.start()

    def _on_analysis_cancelled(self, worker, aborted_client=None):
        """Restore controls and invalidate an aborted Moondream client."""
        if getattr(self, "worker", None) is not worker:
            return
        self.worker = None
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Cancelled")
        if (
            aborted_client is not None
            and self.moondream is aborted_client
            and hasattr(aborted_client, "abort")
        ):
            self.moondream = None
            if hasattr(aborted_client, "close") and callable(
                getattr(aborted_client, "close")
            ):
                _retire_client_in_background(aborted_client)
            if hasattr(self, "model_status"):
                self.model_status.setText("Model not loaded (reload required)")
                self.model_status.setStyleSheet("color: gray;")
        self.run_btn.setEnabled(
            self.moondream is not None and bool(self.current_image_path)
        )

    def on_analysis_progress(self, message: str):
        """Handle progress updates from worker."""
        self.progress_bar.setFormat(message)

    def on_analysis_finished(self, data: dict):
        """Handle analysis completion."""
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("Complete")
        self.run_btn.setEnabled(True)

        result_type = data.get("type")
        result = data.get("result", {})
        self.last_result = data

        if result_type == "caption":
            caption = result.get("caption", str(result))
            self.results_text.setPlainText(f"Caption:\n{caption}")
            self.save_btn.setEnabled(True)

        elif result_type == "query":
            question = data.get("question", "")
            answer = result.get("answer", str(result))
            self.results_text.setPlainText(f"Q: {question}\n\nA: {answer}")
            self.save_btn.setEnabled(True)

        elif result_type == "detect":
            object_type = data.get("object_type", "")
            objects = result.get("objects", [])
            vector_path = result.get("vector_path")
            feature_count = result.get("vector_feature_count", len(objects))

            text = f"Detected '{object_type}': {feature_count} object(s)"
            if vector_path and self.add_to_map_check.isChecked():
                text += "\nBounding boxes added to map."
                self.add_detection_layer(vector_path, object_type)

            self.results_text.setPlainText(text)
            has_results = bool(vector_path and feature_count > 0)
            self.save_btn.setEnabled(has_results)
            self.export_btn.setEnabled(has_results)

        elif result_type == "point":
            description = data.get("description", "")
            points = result.get("points", [])
            vector_path = result.get("vector_path")
            feature_count = result.get("vector_feature_count", len(points))

            text = f"Located '{description}': {feature_count} point(s)"
            if vector_path and self.add_to_map_check.isChecked():
                text += "\nPoints added to map."
                self.add_point_layer(vector_path, description)

            self.results_text.setPlainText(text)
            has_results = bool(vector_path and feature_count > 0)
            self.save_btn.setEnabled(has_results)
            self.export_btn.setEnabled(has_results)

    def on_analysis_error(self, error_message: str):
        """Handle analysis error."""
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Error")
        self.run_btn.setEnabled(True)

        self.results_text.setPlainText(f"Error:\n{error_message}")
        QMessageBox.critical(self, "Error", f"Analysis failed:\n{error_message}")

    def add_detection_layer(self, vector_path: str, object_type: str):
        """Add detection results as a vector layer to QGIS."""
        try:
            layer = QgsVectorLayer(vector_path, f"Detections: {object_type}", "ogr")
            if layer.isValid():
                symbol = layer.renderer().symbol()
                symbol.setColor(self.result_color)
                symbol.symbolLayer(0).setStrokeColor(self.result_color)
                symbol.symbolLayer(0).setStrokeWidth(1.5)
                symbol.symbolLayer(0).setFillColor(
                    QColor(
                        self.result_color.red(),
                        self.result_color.green(),
                        self.result_color.blue(),
                        50,
                    )
                )
                QgsProject.instance().addMapLayer(layer)
                self.iface.mapCanvas().refresh()

        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Failed to add layer:\n{str(e)}")

    def add_point_layer(self, vector_path: str, description: str):
        """Add point results as a vector layer to QGIS."""
        try:
            layer = QgsVectorLayer(vector_path, f"Points: {description}", "ogr")
            if layer.isValid():
                symbol = layer.renderer().symbol()
                symbol.setColor(self.result_color)
                symbol.setSize(4)
                QgsProject.instance().addMapLayer(layer)
                self.iface.mapCanvas().refresh()

        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Failed to add layer:\n{str(e)}")

    def browse_export_dir(self):
        """Open directory dialog for export output."""
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "Select Export Directory",
            "",
        )
        if dir_path:
            self.export_dir_edit.setText(dir_path)

    def export_training_data(self):
        """Export image tiles with detection/point annotations for training."""
        if not self.current_image_path:
            QMessageBox.warning(self, "Warning", "Please load an image first.")
            return

        if not self.last_result:
            QMessageBox.warning(
                self, "Warning", "Please run detection or point analysis first."
            )
            return

        result_type = self.last_result.get("type")
        if result_type not in ["detect", "point"]:
            QMessageBox.warning(
                self,
                "Warning",
                "Export is only available for Detect and Point results.\n"
                "Caption and Query results don't produce spatial data.",
            )
            return

        result = self.last_result.get("result", {})
        vector_path = result.get("vector_path")
        feature_count = result.get("vector_feature_count", 0)
        if not vector_path or feature_count <= 0:
            QMessageBox.warning(self, "Warning", "No spatial results to export.")
            return

        output_dir = self.export_dir_edit.text()
        if not output_dir:
            QMessageBox.warning(self, "Warning", "Please specify an output directory.")
            return

        try:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("Exporting...")
            self.export_btn.setEnabled(False)

            from qgis.PyQt.QtWidgets import QApplication

            QApplication.processEvents()

            # Get export parameters
            export_format = self.export_format_combo.currentText()
            tile_size = self.export_tile_size_spin.value()

            # Runs in the venv subprocess when it exists, keeping the geoai
            # library (and PyTorch) out of the QGIS process. It blocks until
            # done without pumping events, so a second export cannot start
            # while this one is still writing the same tiles.
            from ..core.geoai_task_subprocess import export_geotiff_tiles

            export_geotiff_tiles(
                {
                    "in_raster": self.current_image_path,
                    "out_folder": output_dir,
                    "in_class_data": vector_path,
                    "tile_size": tile_size,
                    "stride": tile_size,  # No overlap for detection training
                    "metadata_format": export_format,
                    "skip_empty_tiles": True,
                },
            )

            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.progress_bar.setFormat("Export complete")

            QMessageBox.information(
                self,
                "Success",
                f"Training data exported to:\n{output_dir}\n\n"
                f"Format: {export_format}\n"
                f"Tile size: {tile_size}x{tile_size}",
            )

        except Exception as e:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Export failed")
            QMessageBox.critical(
                self, "Error", f"Failed to export training data:\n{str(e)}"
            )

        finally:
            self.export_btn.setEnabled(True)

    def save_results(self):
        """Save the current results to a file."""
        if not self.last_result:
            QMessageBox.warning(self, "Warning", "No results to save.")
            return

        result_type = self.last_result.get("type")
        result = self.last_result.get("result", {})

        if result_type in ["detect", "point"]:
            vector_path = result.get("vector_path")
            feature_count = result.get("vector_feature_count", 0)
            if vector_path and feature_count > 0:
                file_path, _ = QFileDialog.getSaveFileName(
                    self,
                    "Save Results",
                    "",
                    "GeoJSON (*.geojson);;Shapefile (*.shp);;GeoPackage (*.gpkg)",
                )
                if file_path:
                    try:
                        self._save_vector_result(vector_path, file_path)
                        QMessageBox.information(
                            self, "Success", f"Saved to:\n{file_path}"
                        )
                    except Exception as e:
                        QMessageBox.critical(
                            self, "Error", f"Failed to save:\n{str(e)}"
                        )
        else:
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Results",
                "",
                "Text File (*.txt)",
            )
            if file_path:
                try:
                    with open(file_path, "w") as f:
                        f.write(self.results_text.toPlainText())
                    QMessageBox.information(self, "Success", f"Saved to:\n{file_path}")
                except Exception as e:
                    QMessageBox.critical(self, "Error", f"Failed to save:\n{str(e)}")

    def reset(self):
        """Reset the widget state."""
        self.results_text.clear()
        self.prompt_edit.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("")
        self.last_result = None
        self.save_btn.setEnabled(False)
        self.export_btn.setEnabled(False)

    def _save_vector_result(self, source_path: str, output_path: str):
        """Save vector results produced by the Moondream worker."""
        lower = output_path.lower()
        if lower.endswith(".geojson"):
            shutil.copy2(source_path, output_path)
            return

        layer = QgsVectorLayer(source_path, "Moondream Result", "ogr")
        if not layer.isValid():
            raise RuntimeError(f"Failed to open vector results: {source_path}")

        if lower.endswith(".shp"):
            driver = "ESRI Shapefile"
        elif lower.endswith(".gpkg"):
            driver = "GPKG"
        else:
            driver = "GPKG"

        if hasattr(QgsVectorFileWriter, "writeAsVectorFormatV3"):
            options = QgsVectorFileWriter.SaveVectorOptions()
            options.driverName = driver
            options.fileEncoding = "UTF-8"
            write_result = QgsVectorFileWriter.writeAsVectorFormatV3(
                layer,
                output_path,
                QgsProject.instance().transformContext(),
                options,
            )
        else:
            write_result = QgsVectorFileWriter.writeAsVectorFormat(
                layer,
                output_path,
                "UTF-8",
                layer.crs(),
                driver,
            )
        error_code = (
            write_result[0] if isinstance(write_result, tuple) else write_result
        )
        if error_code != QgsVectorFileWriter.NoError:
            raise RuntimeError(f"Failed to save vector layer (driver={driver})")

    def cleanup(self):
        """Clean up subprocess clients and worker threads safely."""
        # Detach worker references before aborting so queued callbacks from an
        # intentional cancel are rejected (and any unclaimed client is closed).
        inference_worker = getattr(self, "worker", None)
        load_worker = getattr(self, "model_load_worker", None)
        self.worker = None
        self.model_load_worker = None

        # Abort subprocesses first (lock-free) so blocked workers unblock and
        # release _lock before wait() / close().
        aborted_worker_ids = set()
        if self.moondream is not None and hasattr(self.moondream, "abort"):
            try:
                self.moondream.abort()
                if inference_worker is not None:
                    aborted_worker_ids.add(id(inference_worker))
            except Exception:
                pass
        if load_worker is not None and hasattr(load_worker, "abort"):
            try:
                load_worker.abort()
                aborted_worker_ids.add(id(load_worker))
            except Exception:
                pass

        retained_inference_worker = None
        for attr_name, worker in (
            ("worker", inference_worker),
            ("model_load_worker", load_worker),
        ):
            if worker is None:
                continue
            for sig_name in ("finished", "error", "progress"):
                sig = getattr(worker, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except (TypeError, RuntimeError):
                        pass
            try:
                was_running = worker.isRunning()
                if was_running and not worker.wait(5000):
                    _keep_thread_alive(worker)
                    if attr_name == "worker":
                        retained_inference_worker = worker
                cancel_monitored_worker(
                    worker,
                    was_running=was_running,
                    monitor=getattr(self, "_processing_monitor", None),
                    force=id(worker) in aborted_worker_ids,
                )
            except RuntimeError:
                cancel_monitored_worker(
                    worker,
                    monitor=getattr(self, "_processing_monitor", None),
                    force=id(worker) in aborted_worker_ids,
                )

        client = self.moondream
        self.moondream = None
        if client is not None and hasattr(client, "close"):
            if retained_inference_worker is not None:
                # Defer lock-taking close() off the GUI thread until the
                # retained inference worker finishes.
                _retire_client_in_background(
                    client, wait_worker=retained_inference_worker
                )
            else:
                try:
                    client.close()
                except Exception:
                    pass

    def closeEvent(self, event):
        """Handle widget close event."""
        self.cleanup()
        event.accept()
