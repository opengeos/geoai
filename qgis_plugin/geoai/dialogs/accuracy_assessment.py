"""Accuracy Assessment Dock Widget for GeoAI Plugin.

Provides Raster (confusion matrix, OA, Kappa, Producer's/User's Accuracy,
per-class/mean IoU & F1, Boundary F1/IoU, optional ECE) and Vector
(1-to-1 IoU matching, Precision/Recall/F1, over/under-segmentation error,
split/merge counts, Hausdorff distance, optional TP/FP/FN diagnostic layer)
evaluation inside QGIS via the managed worker subprocess.
"""

from __future__ import annotations

import inspect
import os
import threading
import traceback
from typing import Any, Dict, List, Optional, Tuple

from qgis.PyQt.QtCore import Qt, QThread, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from qgis.core import (
    Qgis,
    QgsCategorizedSymbolRenderer,
    QgsFillSymbol,
    QgsMessageLog,
    QgsProject,
    QgsRasterLayer,
    QgsRendererCategory,
    QgsVectorLayer,
)

from ..core.accuracy_utils import (
    validate_output_paths,
    write_accuracy_json,
    write_raster_accuracy_csv,
    write_vector_accuracy_csv,
)
from ..core.processing_monitor import get_processing_monitor
from ..processing.algorithms import (
    _extract_layer_subset,
    _parse_layer_uri,
    _require_saved_layer,
    _strip_layer_uri,
)
from .processing_monitor import cancel_monitored_worker, monitor_qthread_worker

_LIVE_THREADS = set()


def _is_raster_layer(layer: Any) -> bool:
    if isinstance(QgsRasterLayer, type) and isinstance(layer, QgsRasterLayer):
        return True
    return getattr(layer, "type", lambda: None)() == 1 or hasattr(
        layer, "rasterUnitsPerPixelX"
    )


def _is_vector_layer(layer: Any) -> bool:
    if isinstance(QgsVectorLayer, type) and isinstance(layer, QgsVectorLayer):
        return True
    return hasattr(layer, "fields") and not _is_raster_layer(layer)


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
    _connect_native_finished(thread, _drop)
    if not thread.isRunning():
        _LIVE_THREADS.discard(thread)


def _fmt_num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


class AccuracyAssessmentWorker(QThread):
    """Worker thread executing raster or vector accuracy evaluation."""

    finished = pyqtSignal(str, dict)  # (mode, result_dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, mode: str, action: str, params: Dict[str, Any]):
        super().__init__()
        self.mode = mode
        self.action = action
        self.params = params
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation of the background task."""
        self._cancel_event.set()

    def run(self) -> None:
        """Run accuracy assessment task in the managed worker subprocess."""
        try:
            from ..core.geoai_task_subprocess import run_geoai_task

            kwargs: Dict[str, Any] = {"progress_callback": self.progress.emit}
            if "cancel_event" in inspect.signature(run_geoai_task).parameters:
                kwargs["cancel_event"] = self._cancel_event
            result = run_geoai_task(self.action, self.params, **kwargs)
            if not self._cancel_event.is_set():
                self.finished.emit(self.mode, result or {})
        except Exception as exc:
            if not self._cancel_event.is_set():
                self.error.emit(f"{str(exc)}\n\n{traceback.format_exc()}")


class AccuracyAssessmentDockWidget(QDockWidget):
    """Dock widget for Raster and Vector Accuracy Assessment."""

    def __init__(self, iface, parent=None):
        super().__init__("Accuracy Assessment", parent)
        self.iface = iface
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )

        self.worker: Optional[AccuracyAssessmentWorker] = None
        self._processing_monitor = get_processing_monitor()
        self._last_mode: Optional[str] = None
        self._last_report: Optional[Dict[str, Any]] = None
        self._last_input_paths: List[str] = []

        self._setup_ui()

    def _setup_ui(self) -> None:
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        main_widget = QWidget()
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)

        header = QLabel(
            "<b>Accuracy Assessment</b> — Raster confusion matrix &amp; "
            "Vector object-level evaluation"
        )
        header.setWordWrap(True)
        main_layout.addWidget(header)

        self.mode_tabs = QTabWidget()
        self.mode_tabs.addTab(self._create_raster_tab(), "Raster")
        self.mode_tabs.addTab(self._create_vector_tab(), "Vector")
        main_layout.addWidget(self.mode_tabs)

        self.run_btn = QPushButton("Run Accuracy Assessment")
        self.run_btn.clicked.connect(self.run_assessment)
        main_layout.addWidget(self.run_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: gray;")
        main_layout.addWidget(self.status_label)

        main_layout.addWidget(self._create_results_group())
        main_layout.addStretch()

        scroll_area.setWidget(main_widget)
        self.setWidget(scroll_area)
        self.refresh_layers()

    def _create_raster_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout()
        widget.setLayout(layout)

        layers_group = QGroupBox("Raster Layers")
        layers_layout = QVBoxLayout()
        self.pred_raster_combo = QComboBox()
        self.gt_raster_combo = QComboBox()
        self.prob_raster_combo = QComboBox()
        self.prob_raster_combo.currentIndexChanged.connect(self._on_prob_layer_changed)

        for label, combo in (
            ("Prediction:", self.pred_raster_combo),
            ("Ground Truth:", self.gt_raster_combo),
            ("Probabilities (ECE):", self.prob_raster_combo),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(combo, 1)
            layers_layout.addLayout(row)

        refresh_btn = QPushButton("Refresh layers")
        refresh_btn.clicked.connect(self.refresh_layers)
        layers_layout.addWidget(refresh_btn)
        layers_group.setLayout(layers_layout)
        layout.addWidget(layers_group)

        opts_group = QGroupBox("Options")
        opts_layout = QVBoxLayout()

        band_row = QHBoxLayout()
        band_row.addWidget(QLabel("Band:"))
        self.raster_band_spin = QSpinBox()
        self.raster_band_spin.setRange(1, 999)
        self.raster_band_spin.setValue(1)
        band_row.addWidget(self.raster_band_spin)
        band_row.addWidget(QLabel("Num Classes:"))
        self.num_classes_spin = QSpinBox()
        self.num_classes_spin.setRange(0, 4096)
        self.num_classes_spin.setValue(0)
        self.num_classes_spin.setSpecialValueText("Auto-infer")
        band_row.addWidget(self.num_classes_spin)
        opts_layout.addLayout(band_row)

        names_row = QHBoxLayout()
        names_row.addWidget(QLabel("Class Names:"))
        self.class_names_edit = QLineEdit()
        self.class_names_edit.setPlaceholderText("Optional comma-separated names")
        names_row.addWidget(self.class_names_edit)
        opts_layout.addLayout(names_row)

        ignore_row = QHBoxLayout()
        ignore_row.addWidget(QLabel("Ignore Index:"))
        self.ignore_index_edit = QLineEdit()
        self.ignore_index_edit.setPlaceholderText("Blank = none (e.g. 255)")
        ignore_row.addWidget(self.ignore_index_edit)
        opts_layout.addLayout(ignore_row)

        boundary_row = QHBoxLayout()
        self.boundary_check = QCheckBox("Boundary F1/IoU tolerance (px):")
        self.boundary_check.setChecked(True)
        self.boundary_tol_spin = QSpinBox()
        self.boundary_tol_spin.setRange(0, 100)
        self.boundary_tol_spin.setValue(2)
        self.boundary_check.toggled.connect(self.boundary_tol_spin.setEnabled)
        boundary_row.addWidget(self.boundary_check)
        boundary_row.addWidget(self.boundary_tol_spin)
        opts_layout.addLayout(boundary_row)

        ece_row = QHBoxLayout()
        ece_row.addWidget(QLabel("ECE Bins:"))
        self.ece_bins_spin = QSpinBox()
        self.ece_bins_spin.setRange(1, 100)
        self.ece_bins_spin.setValue(10)
        self.ece_bins_spin.setEnabled(False)
        ece_row.addWidget(self.ece_bins_spin)
        opts_layout.addLayout(ece_row)

        opts_group.setLayout(opts_layout)
        layout.addWidget(opts_group)
        layout.addStretch()
        return widget

    def _create_vector_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout()
        widget.setLayout(layout)

        layers_group = QGroupBox("Vector Layers")
        layers_layout = QVBoxLayout()
        self.pred_vector_combo = QComboBox()
        self.gt_vector_combo = QComboBox()
        self.pred_vector_combo.currentIndexChanged.connect(
            self._refresh_vector_class_fields
        )
        self.gt_vector_combo.currentIndexChanged.connect(
            self._refresh_vector_class_fields
        )

        for label, combo in (
            ("Prediction:", self.pred_vector_combo),
            ("Ground Truth:", self.gt_vector_combo),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(combo, 1)
            layers_layout.addLayout(row)

        refresh_btn = QPushButton("Refresh layers")
        refresh_btn.clicked.connect(self.refresh_layers)
        layers_layout.addWidget(refresh_btn)
        layers_group.setLayout(layers_layout)
        layout.addWidget(layers_group)

        opts_group = QGroupBox("Matching && Attributes")
        opts_layout = QVBoxLayout()

        iou_row = QHBoxLayout()
        iou_row.addWidget(QLabel("IoU Threshold:"))
        self.iou_threshold_spin = QDoubleSpinBox()
        self.iou_threshold_spin.setRange(0.05, 1.0)
        self.iou_threshold_spin.setSingleStep(0.05)
        self.iou_threshold_spin.setValue(0.5)
        iou_row.addWidget(self.iou_threshold_spin)
        opts_layout.addLayout(iou_row)

        pcls_row = QHBoxLayout()
        pcls_row.addWidget(QLabel("Pred Class Field:"))
        self.pred_class_combo = QComboBox()
        pcls_row.addWidget(self.pred_class_combo, 1)
        opts_layout.addLayout(pcls_row)

        gcls_row = QHBoxLayout()
        gcls_row.addWidget(QLabel("GT Class Field:"))
        self.gt_class_combo = QComboBox()
        gcls_row.addWidget(self.gt_class_combo, 1)
        opts_layout.addLayout(gcls_row)

        self.hausdorff_check = QCheckBox("Compute Hausdorff boundary distance")
        self.hausdorff_check.setChecked(True)
        opts_layout.addWidget(self.hausdorff_check)

        opts_group.setLayout(opts_layout)
        layout.addWidget(opts_group)

        diag_group = QGroupBox("Diagnostic Layer (Optional)")
        diag_layout = QVBoxLayout()
        self.diag_vector_check = QCheckBox("Save TP / FP / FN diagnostic polygons")
        self.diag_vector_check.toggled.connect(self._on_diag_toggled)
        diag_layout.addWidget(self.diag_vector_check)

        diag_row = QHBoxLayout()
        self.diag_output_edit = QLineEdit()
        self.diag_output_edit.setPlaceholderText("Auto-named *_accuracy_diag.gpkg")
        self.diag_browse_btn = QPushButton("Browse...")
        self.diag_browse_btn.clicked.connect(self.browse_diagnostic_vector)
        diag_row.addWidget(self.diag_output_edit, 1)
        diag_row.addWidget(self.diag_browse_btn)
        self.diag_output_row = QWidget()
        diag_row.setContentsMargins(0, 0, 0, 0)
        self.diag_output_row.setLayout(diag_row)
        self.diag_output_row.setEnabled(False)
        diag_layout.addWidget(self.diag_output_row)

        self.add_diag_to_map_check = QCheckBox("Load diagnostic layer onto map")
        self.add_diag_to_map_check.setChecked(True)
        self.add_diag_to_map_check.setEnabled(False)
        diag_layout.addWidget(self.add_diag_to_map_check)

        diag_group.setLayout(diag_layout)
        layout.addWidget(diag_group)
        layout.addStretch()
        return widget

    def _create_results_group(self) -> QGroupBox:
        group = QGroupBox("Results")
        layout = QVBoxLayout()

        self.summary_label = QLabel("No evaluation run yet.")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.results_tabs = QTabWidget()
        self.per_class_table = QTableWidget()
        self.per_class_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.per_class_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.results_tabs.addTab(self.per_class_table, "Per-Class Metrics")

        self.cm_table = QTableWidget()
        self.cm_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cm_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.results_tabs.addTab(self.cm_table, "Confusion Matrix")

        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setMaximumHeight(140)
        self.results_tabs.addTab(self.results_text, "Log")
        layout.addWidget(self.results_tabs)

        export_row = QHBoxLayout()
        self.export_json_btn = QPushButton("Export JSON...")
        self.export_json_btn.setEnabled(False)
        self.export_json_btn.clicked.connect(self.export_json)
        self.export_csv_btn = QPushButton("Export CSV...")
        self.export_csv_btn.setEnabled(False)
        self.export_csv_btn.clicked.connect(self.export_csv)
        export_row.addWidget(self.export_json_btn)
        export_row.addWidget(self.export_csv_btn)
        layout.addLayout(export_row)

        group.setLayout(layout)
        return group

    # ---- Layer management ----

    def _on_prob_layer_changed(self) -> None:
        has_prob = bool(self.prob_raster_combo.currentData())
        self.ece_bins_spin.setEnabled(has_prob)

    def _on_diag_toggled(self, checked: bool) -> None:
        self.diag_output_row.setEnabled(checked)
        self.add_diag_to_map_check.setEnabled(checked)

    def refresh_layers(self) -> None:
        """Populate raster and vector combo boxes from the active QGIS project."""
        layers = list(QgsProject.instance().mapLayers().values())
        raster_layers = [lyr for lyr in layers if _is_raster_layer(lyr)]
        vector_layers = [lyr for lyr in layers if _is_vector_layer(lyr)]

        for combo in (self.pred_raster_combo, self.gt_raster_combo):
            prev = combo.currentData()
            combo.clear()
            for lyr in raster_layers:
                combo.addItem(lyr.name(), lyr.id())
            if prev:
                idx = combo.findData(prev)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
        if self.gt_raster_combo.count() > 1 and (
            self.gt_raster_combo.currentData() == self.pred_raster_combo.currentData()
        ):
            self.gt_raster_combo.setCurrentIndex(1)

        prev_prob = self.prob_raster_combo.currentData()
        self.prob_raster_combo.clear()
        self.prob_raster_combo.addItem("(None)", "")
        for lyr in raster_layers:
            self.prob_raster_combo.addItem(lyr.name(), lyr.id())
        if prev_prob:
            idx = self.prob_raster_combo.findData(prev_prob)
            if idx >= 0:
                self.prob_raster_combo.setCurrentIndex(idx)

        for combo in (self.pred_vector_combo, self.gt_vector_combo):
            prev = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for lyr in vector_layers:
                combo.addItem(lyr.name(), lyr.id())
            if prev:
                idx = combo.findData(prev)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)
        if self.gt_vector_combo.count() > 1 and (
            self.gt_vector_combo.currentData() == self.pred_vector_combo.currentData()
        ):
            self.gt_vector_combo.setCurrentIndex(1)

        self._refresh_vector_class_fields()

    def _populate_field_combo(self, combo: QComboBox, layer: Any) -> None:
        prev = combo.currentData()
        combo.clear()
        combo.addItem("(None - class-agnostic)", "")
        if layer is not None and hasattr(layer, "fields"):
            try:
                for field in layer.fields():
                    name = field.name()
                    combo.addItem(name, name)
            except Exception:
                pass
        if prev:
            idx = combo.findData(prev)
            if idx >= 0:
                combo.setCurrentIndex(idx)

    def _refresh_vector_class_fields(self) -> None:
        project = QgsProject.instance()
        pred = project.mapLayer(self.pred_vector_combo.currentData() or "")
        gt = project.mapLayer(self.gt_vector_combo.currentData() or "")
        self._populate_field_combo(self.pred_class_combo, pred)
        self._populate_field_combo(self.gt_class_combo, gt)

    def browse_diagnostic_vector(self) -> None:
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Diagnostic Polygons",
            "",
            "GeoPackage (*.gpkg);;GeoJSON (*.geojson);;Shapefile (*.shp);;All files (*.*)",
        )
        if file_path:
            self.diag_output_edit.setText(file_path)

    # ---- Validation & execution ----

    def _build_raster_request(self) -> Tuple[str, Dict[str, Any], List[str]]:
        project = QgsProject.instance()
        pred = project.mapLayer(self.pred_raster_combo.currentData() or "")
        gt = project.mapLayer(self.gt_raster_combo.currentData() or "")
        prob_id = self.prob_raster_combo.currentData() or ""
        prob = project.mapLayer(prob_id) if prob_id else None

        if pred is None or gt is None:
            raise ValueError(
                "Please select both a prediction and a ground-truth raster layer."
            )
        if pred.id() == gt.id():
            raise ValueError(
                "Prediction and ground-truth raster layers must be different."
            )
        if pred.crs() != gt.crs():
            raise ValueError(
                f"Prediction CRS ({pred.crs().userFriendlyIdentifier()}) does not "
                f"match ground-truth CRS ({gt.crs().userFriendlyIdentifier()})."
            )
        for lyr in (pred, gt, prob):
            if lyr is None:
                continue
            path = _strip_layer_uri(str(lyr.source()))
            if not os.path.isfile(path):
                raise ValueError(
                    f"'{lyr.name()}' is not a raster file on disk. "
                    "Export it to GeoTIFF first."
                )
            _require_saved_layer(lyr)

        pred_path = os.path.abspath(_strip_layer_uri(str(pred.source())))
        gt_path = os.path.abspath(_strip_layer_uri(str(gt.source())))
        prob_path = (
            os.path.abspath(_strip_layer_uri(str(prob.source())))
            if prob is not None
            else None
        )

        raw_nc = self.num_classes_spin.value()
        if raw_nc == 1:
            raise ValueError("Num Classes must be 0 (auto-infer) or >= 2.")
        num_classes = raw_nc if raw_nc >= 2 else None

        names_raw = self.class_names_edit.text().strip()
        class_names = (
            [p.strip() for p in names_raw.split(",") if p.strip()]
            if names_raw
            else None
        )
        if class_names is not None and num_classes is not None:
            if len(class_names) != num_classes:
                raise ValueError(
                    f"Class Names count ({len(class_names)}) must match "
                    f"Num Classes ({num_classes})."
                )

        ignore_raw = self.ignore_index_edit.text().strip()
        ignore_index: Optional[int] = None
        if ignore_raw:
            try:
                ignore_index = int(ignore_raw)
            except ValueError as exc:
                raise ValueError(
                    f"Ignore Index must be an integer, got {ignore_raw!r}."
                ) from exc

        boundary_tol = (
            self.boundary_tol_spin.value() if self.boundary_check.isChecked() else None
        )
        params: Dict[str, Any] = {
            "prediction_path": pred_path,
            "ground_truth_path": gt_path,
            "probabilities_path": prob_path,
            "band": self.raster_band_spin.value(),
            "num_classes": num_classes,
            "class_names": class_names,
            "ignore_index": ignore_index,
            "boundary_tolerance": boundary_tol,
            "n_bins": self.ece_bins_spin.value(),
        }
        inputs = [p for p in (pred_path, gt_path, prob_path) if p]
        return "compute_confusion_matrix_report", params, inputs

    def _build_vector_request(self) -> Tuple[str, Dict[str, Any], List[str]]:
        project = QgsProject.instance()
        pred = project.mapLayer(self.pred_vector_combo.currentData() or "")
        gt = project.mapLayer(self.gt_vector_combo.currentData() or "")
        if pred is None or gt is None:
            raise ValueError(
                "Please select both a prediction and a ground-truth vector layer."
            )

        _require_saved_layer(pred)
        _require_saved_layer(gt)
        pred_path_raw, pred_layer, pred_uri_sub = _parse_layer_uri(str(pred.source()))
        gt_path_raw, gt_layer, gt_uri_sub = _parse_layer_uri(str(gt.source()))
        pred_where = _extract_layer_subset(pred, pred_uri_sub)
        gt_where = _extract_layer_subset(gt, gt_uri_sub)

        if not os.path.isfile(pred_path_raw):
            raise ValueError(
                f"'{pred.name()}' is not a vector file on disk. Save it first."
            )
        if not os.path.isfile(gt_path_raw):
            raise ValueError(
                f"'{gt.name()}' is not a vector file on disk. Save it first."
            )

        pred_path = os.path.abspath(pred_path_raw)
        gt_path = os.path.abspath(gt_path_raw)
        if (
            os.path.normcase(pred_path) == os.path.normcase(gt_path)
            and (pred_layer or "") == (gt_layer or "")
            and (pred_where or "") == (gt_where or "")
        ):
            raise ValueError(
                "Prediction and ground-truth vector layers must differ "
                "(different file, sublayer, or filter)."
            )

        pred_cls = self.pred_class_combo.currentData() or ""
        gt_cls = self.gt_class_combo.currentData() or ""
        if bool(pred_cls) != bool(gt_cls):
            raise ValueError(
                "Select both Prediction and Ground-Truth class fields, "
                "or leave both as (None - class-agnostic)."
            )

        diag_path = ""
        if self.diag_vector_check.isChecked():
            diag_path = self.diag_output_edit.text().strip()
            if not diag_path:
                stem = os.path.splitext(pred_path)[0]
                diag_path = f"{stem}_accuracy_diag.gpkg"
                self.diag_output_edit.setText(diag_path)
            diag_path = os.path.abspath(diag_path)
            validate_output_paths([pred_path, gt_path], [diag_path])
            if os.path.exists(diag_path):
                reply = QMessageBox.question(
                    self,
                    "Overwrite Existing File",
                    f"The diagnostic output file already exists:\n{diag_path}\n\nOverwrite?",
                )
                if reply != QMessageBox.StandardButton.Yes:
                    raise ValueError("")  # cancelled silently by user

        params: Dict[str, Any] = {
            "pred_path": pred_path,
            "gt_path": gt_path,
            "iou_threshold": self.iou_threshold_spin.value(),
            "class_col": None,
            "pred_class_col": pred_cls or None,
            "gt_class_col": gt_cls or None,
            "compute_hausdorff": self.hausdorff_check.isChecked(),
            "output_diagnostic_vector": diag_path,
        }
        if pred_layer:
            params["pred_layer"] = pred_layer
        if pred_where:
            params["pred_where"] = pred_where
        if gt_layer:
            params["gt_layer"] = gt_layer
        if gt_where:
            params["gt_where"] = gt_where
        return "evaluate_vector_predictions", params, [pred_path, gt_path]

    def run_assessment(self) -> None:
        """Validate inputs and start accuracy evaluation in a worker thread."""
        if self.worker is not None and self.worker.isRunning():
            self.show_error("An accuracy assessment is already running.")
            return

        mode = "raster" if self.mode_tabs.currentIndex() == 0 else "vector"
        try:
            if mode == "raster":
                action, params, input_paths = self._build_raster_request()
            else:
                action, params, input_paths = self._build_vector_request()
        except ValueError as exc:
            msg = str(exc)
            if msg:
                self.show_error(msg)
            return

        diag_out = params.get("output_diagnostic_vector") or ""
        retained = getattr(self, "_retained_workers", None)
        if diag_out and retained:
            req_norm = os.path.normcase(os.path.abspath(diag_out))
            for old_worker in list(retained):
                if not old_worker.isRunning():
                    retained.discard(old_worker)
                    continue
                old_diag = (getattr(old_worker, "params", None) or {}).get(
                    "output_diagnostic_vector"
                ) or ""
                if old_diag and os.path.normcase(os.path.abspath(old_diag)) == req_norm:
                    QMessageBox.warning(
                        self,
                        "Accuracy Assessment Busy",
                        "A cancelled task is still writing to the same diagnostic "
                        "output path. Please wait or choose another file.",
                    )
                    return

        self._last_input_paths = input_paths
        self.run_btn.setEnabled(False)
        self.export_json_btn.setEnabled(False)
        self.export_csv_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.status_label.setText(f"Running {mode} accuracy assessment...")
        self.status_label.setStyleSheet("color: orange;")
        self.results_text.clear()

        worker = AccuracyAssessmentWorker(mode, action, params)
        self.worker = worker
        worker.finished.connect(
            lambda m, r, w=worker: (
                self._on_finished(m, r) if self.worker is w else None
            )
        )
        worker.error.connect(
            lambda msg, w=worker: (self._on_error(msg) if self.worker is w else None)
        )
        worker.progress.connect(
            lambda msg, w=worker: (self._on_progress(msg) if self.worker is w else None)
        )
        monitor_qthread_worker(
            self,
            worker,
            f"Accuracy Assessment ({mode.title()})",
            prefix="accuracy-assessment",
            monitor=self._processing_monitor,
            cancel_callback=worker.cancel,
            on_cancelled=lambda w=worker: self._on_cancelled(w),
        )
        worker.start()

    def _on_cancelled(self, worker: AccuracyAssessmentWorker) -> None:
        if self.worker is not worker:
            return
        self.worker = None
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.run_btn.setEnabled(True)
        self.status_label.setText("Cancelled")
        self.status_label.setStyleSheet("color: gray;")
        self.log_message("Accuracy assessment cancelled.")

    def _on_progress(self, message: str) -> None:
        self.status_label.setText(message)
        self.results_text.append(message)

    def _on_error(self, error_message: str) -> None:
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.run_btn.setEnabled(True)
        self.status_label.setText("Accuracy assessment failed")
        self.status_label.setStyleSheet("color: red;")
        self.results_text.append(f"Error: {error_message}")
        self.show_error(f"Accuracy assessment failed:\n{error_message}")

    def _on_finished(self, mode: str, result: Dict[str, Any]) -> None:
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.run_btn.setEnabled(True)
        self.status_label.setText("Accuracy assessment complete!")
        self.status_label.setStyleSheet("color: green;")

        report = result.get("report") or {}
        self._last_mode = mode
        self._last_report = report
        self.export_json_btn.setEnabled(bool(report))
        self.export_csv_btn.setEnabled(bool(report))

        if mode == "raster":
            self._display_raster_report(report)
        else:
            self._display_vector_report(report)
            diag_path = result.get("output_diagnostic_vector") or ""
            if diag_path and self.add_diag_to_map_check.isChecked():
                self._load_diagnostic_layer(diag_path)

        self.log_message(f"{mode.title()} accuracy assessment completed.")

    def _display_raster_report(self, report: Dict[str, Any]) -> None:
        summary = (
            f"<b>OA:</b> {_fmt_num(report.get('overall_accuracy'))} &nbsp; "
            f"<b>Kappa:</b> {_fmt_num(report.get('cohen_kappa'))} &nbsp; "
            f"<b>mIoU:</b> {_fmt_num(report.get('mean_iou'))} &nbsp; "
            f"<b>mF1:</b> {_fmt_num(report.get('mean_f1'))}<br>"
            f"<b>Mean PA:</b> {_fmt_num(report.get('mean_producers_accuracy'))} &nbsp; "
            f"<b>Mean UA:</b> {_fmt_num(report.get('mean_users_accuracy'))} &nbsp; "
            f"<b>Boundary F1:</b> {_fmt_num(report.get('mean_boundary_f1'))} &nbsp; "
            f"<b>ECE:</b> {_fmt_num(report.get('ece'))}"
        )
        self.summary_label.setText(summary)

        class_names = list(report.get("class_names") or [])
        per_class = report.get("per_class") or {}
        headers = ["Class", "IoU", "F1", "PA", "UA", "B-F1", "B-IoU", "Support"]
        self.per_class_table.clear()
        self.per_class_table.setColumnCount(len(headers))
        self.per_class_table.setHorizontalHeaderLabels(headers)
        self.per_class_table.setRowCount(len(class_names))
        for r, name in enumerate(class_names):
            entry = per_class.get(str(name)) or {}
            vals = [
                str(name),
                _fmt_num(entry.get("iou")),
                _fmt_num(entry.get("f1")),
                _fmt_num(entry.get("producers_accuracy")),
                _fmt_num(entry.get("users_accuracy")),
                _fmt_num(entry.get("boundary_f1")),
                _fmt_num(entry.get("boundary_iou")),
                str(entry.get("support", 0)),
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if c > 0:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.per_class_table.setItem(r, c, item)

        cm = report.get("confusion_matrix") or []
        self.cm_table.clear()
        n = len(cm)
        labels = [str(name) for name in class_names[:n]] or [str(i) for i in range(n)]
        self.cm_table.setRowCount(n)
        self.cm_table.setColumnCount(n)
        self.cm_table.setHorizontalHeaderLabels([f"P:{lbl}" for lbl in labels])
        self.cm_table.setVerticalHeaderLabels([f"GT:{lbl}" for lbl in labels])
        for r, row in enumerate(cm):
            for c, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.cm_table.setItem(r, c, item)

    def _display_vector_report(self, report: Dict[str, Any]) -> None:
        summary = (
            f"<b>TP/FP/FN:</b> {report.get('tp', 0)} / {report.get('fp', 0)} / "
            f"{report.get('fn', 0)} &nbsp; "
            f"<b>P:</b> {_fmt_num(report.get('precision'))} &nbsp; "
            f"<b>R:</b> {_fmt_num(report.get('recall'))} &nbsp; "
            f"<b>F1:</b> {_fmt_num(report.get('f1'))}<br>"
            f"<b>Mean IoU:</b> {_fmt_num(report.get('mean_matched_iou'))} &nbsp; "
            f"<b>OS:</b> {_fmt_num(report.get('over_segmentation_error'))} &nbsp; "
            f"<b>US:</b> {_fmt_num(report.get('under_segmentation_error'))} &nbsp; "
            f"<b>Splits/Merges:</b> {report.get('split_count', 0)}/"
            f"{report.get('merge_count', 0)}<br>"
            f"<b>Hausdorff (mean/med/max):</b> "
            f"{_fmt_num(report.get('mean_hausdorff_distance'), 3)} / "
            f"{_fmt_num(report.get('median_hausdorff_distance'), 3)} / "
            f"{_fmt_num(report.get('max_hausdorff_distance'), 3)}"
        )
        self.summary_label.setText(summary)

        per_class = report.get("per_class") or {}
        rows = [("ALL", report)] + [
            (str(k), v) for k, v in sorted(per_class.items(), key=lambda kv: str(kv[0]))
        ]
        headers = ["Class", "TP", "FP", "FN", "P", "R", "F1", "mIoU", "OS", "US"]
        self.per_class_table.clear()
        self.per_class_table.setColumnCount(len(headers))
        self.per_class_table.setHorizontalHeaderLabels(headers)
        self.per_class_table.setRowCount(len(rows))
        for r, (name, data) in enumerate(rows):
            vals = [
                name,
                str(data.get("tp", 0)),
                str(data.get("fp", 0)),
                str(data.get("fn", 0)),
                _fmt_num(data.get("precision")),
                _fmt_num(data.get("recall")),
                _fmt_num(data.get("f1")),
                _fmt_num(data.get("mean_matched_iou")),
                _fmt_num(data.get("over_segmentation_error")),
                _fmt_num(data.get("under_segmentation_error")),
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if c > 0:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.per_class_table.setItem(r, c, item)

        self.cm_table.clear()
        self.cm_table.setRowCount(0)
        self.cm_table.setColumnCount(0)

    def _load_diagnostic_layer(self, diag_path: str) -> None:
        source = diag_path
        stem, ext = os.path.splitext(os.path.basename(diag_path))
        if ext.lower() == ".gpkg":
            # An existing multi-layer GeoPackage keeps its other layers.
            source = f"{diag_path}|layername={stem}"
        layer = QgsVectorLayer(source, "Accuracy Diagnostic (TP/FP/FN)", "ogr")
        if not layer.isValid():
            self.log_message(
                f"Failed to load diagnostic layer: {diag_path}", level=Qgis.Warning
            )
            return
        try:
            categories = [
                QgsRendererCategory(
                    "TP",
                    QgsFillSymbol.createSimple(
                        {
                            "color": "46,125,50,110",
                            "outline_color": "27,94,32,255",
                            "outline_width": "0.5",
                        }
                    ),
                    "True Positive (TP)",
                ),
                QgsRendererCategory(
                    "FP",
                    QgsFillSymbol.createSimple(
                        {
                            "color": "211,47,47,110",
                            "outline_color": "183,28,28,255",
                            "outline_width": "0.5",
                        }
                    ),
                    "False Positive (FP)",
                ),
                QgsRendererCategory(
                    "FN",
                    QgsFillSymbol.createSimple(
                        {
                            "color": "245,124,0,110",
                            "outline_color": "230,81,0,255",
                            "outline_width": "0.5",
                        }
                    ),
                    "False Negative (FN)",
                ),
            ]
            layer.setRenderer(QgsCategorizedSymbolRenderer("status", categories))
            layer.triggerRepaint()
        except Exception:
            pass
        project = QgsProject.instance()
        # A rerun replaces the file, so drop the layer that showed the old results.
        stale = [
            lyr.id()
            for lyr in project.mapLayers().values()
            if _is_vector_layer(lyr) and str(lyr.source()) == source
        ]
        if stale:
            project.removeMapLayers(stale)
        project.addMapLayer(layer)

    # ---- Export ----

    def export_json(self) -> None:
        if not self._last_report:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Accuracy Report (JSON)", "", "JSON files (*.json)"
        )
        if not file_path:
            return
        try:
            validate_output_paths(self._last_input_paths, [file_path])
            write_accuracy_json(self._last_report, file_path)
            self.log_message(f"Exported JSON report to {file_path}")
        except Exception as exc:
            self.show_error(f"Failed to export JSON report:\n{exc}")

    def export_csv(self) -> None:
        if not self._last_report:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Accuracy Report (CSV)", "", "CSV files (*.csv)"
        )
        if not file_path:
            return
        try:
            validate_output_paths(self._last_input_paths, [file_path])
            if self._last_mode == "raster":
                write_raster_accuracy_csv(self._last_report, file_path)
            else:
                write_vector_accuracy_csv(self._last_report, file_path)
            self.log_message(f"Exported CSV report to {file_path}")
        except Exception as exc:
            self.show_error(f"Failed to export CSV report:\n{exc}")

    # ---- Utility & lifecycle ----

    def show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Accuracy Assessment Error", message)
        self.log_message(message, level=Qgis.Critical)

    def log_message(self, message: str, level=Qgis.Info) -> None:
        QgsMessageLog.logMessage(message, "GeoAI - Accuracy Assessment", level)

    def cleanup(self) -> None:
        worker = self.worker
        self.worker = None
        if worker is not None:
            for sig_name in ("finished", "error", "progress"):
                sig = getattr(worker, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except (TypeError, RuntimeError):
                        pass
            was_running = worker.isRunning()
            if was_running:
                worker.cancel()
                if not worker.wait(5000):
                    _keep_thread_alive(worker)
                    retained = getattr(self, "_retained_workers", None)
                    if retained is None:
                        retained = set()
                        self._retained_workers = retained
                    retained.add(worker)

                    def _drop_retained(*_args, w=worker, s=retained):
                        s.discard(w)

                    _connect_native_finished(worker, _drop_retained)
                    if not worker.isRunning():
                        retained.discard(worker)
            cancel_monitored_worker(
                worker,
                was_running=was_running,
                monitor=getattr(self, "_processing_monitor", None),
            )

        if hasattr(self, "progress_bar"):
            self.progress_bar.setVisible(False)
            self.progress_bar.setRange(0, 100)
        if hasattr(self, "run_btn"):
            self.run_btn.setEnabled(True)
        if hasattr(self, "status_label"):
            self.status_label.setText("Ready")
            self.status_label.setStyleSheet("color: gray;")

    def closeEvent(self, event) -> None:
        self.cleanup()
        super().closeEvent(event)
