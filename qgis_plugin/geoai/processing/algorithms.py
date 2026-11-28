"""Native QGIS Processing algorithms backed by the GeoAI worker subprocess."""

from __future__ import annotations

import os
import re
import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple

from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon

try:
    import qgis.core as _qgis_core
except ImportError:
    _qgis_core = None

from ..core.geoai_task_subprocess import TaskCancelledError, run_geoai_task
from ..core.processing_monitor import get_processing_monitor

_PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_FRACTION_RE = re.compile(
    r"(?:epoch|tile|batch|step|patch|window)\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE
)


def _real_class(name: str):
    """Return a real class from ``qgis.core`` or None when mocked/unavailable."""
    if _qgis_core is None:
        return None
    obj = getattr(_qgis_core, name, None)
    return obj if isinstance(obj, type) else None


class _FallbackParameterDefinition:
    """Lightweight parameter descriptor used when ``qgis.core`` is mocked."""

    def __init__(
        self,
        name: str,
        description: str = "",
        defaultValue: Any = None,
        optional: bool = False,
        **kwargs: Any,
    ) -> None:
        self._name = name
        self._description = description
        self._default = defaultValue
        self._optional = optional
        self.extra = kwargs

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._description

    def defaultValue(self) -> Any:
        return self._default

    def flags(self) -> int:
        return 1 if self._optional else 0


class _FallbackProcessingAlgorithm:
    """Pure-Python fallback base class when ``qgis.core`` is mocked in tests."""

    def __init__(self) -> None:
        self._parameters: List[Any] = []

    def addParameter(self, parameter: Any, createOutput: bool = False) -> None:
        self._parameters.append(parameter)

    def parameterDefinitions(self) -> List[Any]:
        return list(self._parameters)

    def parameterDefinition(self, name: str) -> Optional[Any]:
        for param in self._parameters:
            if param.name() == name:
                return param
        return None

    def _raw_param(self, parameters: Dict[str, Any], name: str) -> Any:
        if name in parameters and parameters[name] is not None:
            return parameters[name]
        defn = self.parameterDefinition(name)
        return defn.defaultValue() if defn is not None else None

    def parameterAsString(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> str:
        val = self._raw_param(parameters, name)
        return "" if val is None else str(val)

    def parameterAsFile(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> str:
        return self.parameterAsString(parameters, name, _context)

    def parameterAsFileOutput(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> str:
        return self.parameterAsString(parameters, name, _context)

    def parameterAsOutputLayer(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> str:
        return self.parameterAsString(parameters, name, _context)

    def parameterAsInt(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> int:
        val = self._raw_param(parameters, name)
        return int(val) if val is not None else 0

    def parameterAsDouble(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> float:
        val = self._raw_param(parameters, name)
        return float(val) if val is not None else 0.0

    def parameterAsBool(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> bool:
        return bool(self._raw_param(parameters, name))

    def parameterAsEnum(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> int:
        val = self._raw_param(parameters, name)
        return int(val) if val is not None else 0

    def parameterAsRasterLayer(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> Any:
        return self._raw_param(parameters, name)

    def parameterAsVectorLayer(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> Any:
        return self._raw_param(parameters, name)

    def parameterAsLayer(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> Any:
        return self._raw_param(parameters, name)


_QgsProcessingAlgorithmBase = (
    _real_class("QgsProcessingAlgorithm") or _FallbackProcessingAlgorithm
)

_RealProcessingException = _real_class("QgsProcessingException")
if _RealProcessingException is not None and issubclass(
    _RealProcessingException, BaseException
):
    QgsProcessingException = _RealProcessingException
else:

    class QgsProcessingException(RuntimeError):
        """Fallback processing exception when QGIS core is mocked."""


def _make_param_factory(qgis_name: str):
    """Return the real QGIS parameter class or a lightweight fallback."""
    real = _real_class(qgis_name)
    if real is not None:
        return real

    class _FallbackParam(_FallbackParameterDefinition):
        param_type = qgis_name

        def __init__(self, name: str, description: str = "", *args: Any, **kwargs: Any):
            super().__init__(name, description, **kwargs)
            self.args = args

    _FallbackParam.__name__ = qgis_name
    return _FallbackParam


QgsProcessingParameterRasterLayer = _make_param_factory(
    "QgsProcessingParameterRasterLayer"
)
QgsProcessingParameterVectorLayer = _make_param_factory(
    "QgsProcessingParameterVectorLayer"
)
QgsProcessingParameterMapLayer = _make_param_factory("QgsProcessingParameterMapLayer")
QgsProcessingParameterFile = _make_param_factory("QgsProcessingParameterFile")
QgsProcessingParameterNumber = _make_param_factory("QgsProcessingParameterNumber")
QgsProcessingParameterString = _make_param_factory("QgsProcessingParameterString")
QgsProcessingParameterBoolean = _make_param_factory("QgsProcessingParameterBoolean")
QgsProcessingParameterEnum = _make_param_factory("QgsProcessingParameterEnum")
QgsProcessingParameterRasterDestination = _make_param_factory(
    "QgsProcessingParameterRasterDestination"
)
QgsProcessingParameterVectorDestination = _make_param_factory(
    "QgsProcessingParameterVectorDestination"
)
QgsProcessingParameterFolderDestination = _make_param_factory(
    "QgsProcessingParameterFolderDestination"
)


def _number_type(kind: str) -> Any:
    """Resolve Integer/Double enum across QGIS 3 (Qt5) and QGIS 4 (Qt6)."""
    type_enum = getattr(QgsProcessingParameterNumber, "Type", None)
    if type_enum is not None and hasattr(type_enum, kind):
        return getattr(type_enum, kind)
    return getattr(QgsProcessingParameterNumber, kind, 0 if kind == "Integer" else 1)


def _file_behavior(kind: str) -> Any:
    """Resolve File/Folder behavior enum across QGIS 3 (Qt5) and QGIS 4 (Qt6)."""
    behavior_enum = getattr(QgsProcessingParameterFile, "Behavior", None)
    if behavior_enum is not None and hasattr(behavior_enum, kind):
        return getattr(behavior_enum, kind)
    return getattr(QgsProcessingParameterFile, kind, 0 if kind == "File" else 1)


def _parse_progress_percent(message: str) -> Optional[float]:
    """Extract a 0-100 percentage from a worker progress line when available."""
    match = _PERCENT_RE.search(message)
    if match:
        value = float(match.group(1))
        if 0.0 <= value <= 100.0:
            return value
    frac = _FRACTION_RE.search(message)
    if frac:
        current = int(frac.group(1))
        total = int(frac.group(2))
        if total > 0:
            return max(0.0, min(100.0, round(current * 100.0 / total, 1)))
    return None


def _parse_layer_uri(source: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Split a QGIS layer URI into ``(file_path, layer_name, subset_sql)``."""
    if not source:
        return "", None, None
    parts = source.split("|")
    path = parts[0]
    layer_name: Optional[str] = None
    subset_sql: Optional[str] = None
    for part in parts[1:]:
        if part.startswith("layername=") and layer_name is None:
            value = part[len("layername=") :].strip()
            if value:
                layer_name = value
        elif part.startswith("subset=") and subset_sql is None:
            value = part[len("subset=") :].strip()
            if value:
                subset_sql = value
    return path, layer_name, subset_sql


def _split_layer_uri(source: str) -> Tuple[str, Optional[str]]:
    """Split a QGIS layer URI into ``(file_path, layer_name)``."""
    path, layer_name, _subset = _parse_layer_uri(source)
    return path, layer_name


def _extract_layer_subset(layer: Any, uri_subset: Optional[str]) -> Optional[str]:
    """Return the active QGIS subset expression from ``layer`` or its URI."""
    subset_fn = getattr(layer, "subsetString", None)
    if callable(subset_fn):
        try:
            raw = subset_fn()
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        except Exception:
            pass  # nosec B110
    return uri_subset


def _strip_layer_uri(source: str) -> str:
    """Strip OGR/GDAL sublayer URI suffixes such as ``|layername=...``."""
    return _split_layer_uri(source)[0]


def _validate_overlap(overlap: int, window_size: int, size_label: str) -> None:
    """Ensure sliding-window overlap is strictly smaller than the tile size."""
    if window_size <= 0 or overlap < 0 or overlap >= window_size:
        raise QgsProcessingException(
            f"OVERLAP ({overlap}) must satisfy 0 <= OVERLAP < {size_label} "
            f"({window_size})."
        )


def _plugin_icon() -> QIcon:
    """Load the GeoAI plugin icon for Processing algorithms."""
    icon_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "icons")
    for candidate in ("icon.png", "segment.svg"):
        path = os.path.join(icon_dir, candidate)
        if os.path.exists(path):
            return QIcon(path)
    return QIcon()


class _BaseGeoAIAlgorithm(_QgsProcessingAlgorithmBase):
    """Shared base class for GeoAI Processing Toolbox algorithms.

    Delegates execution to ``run_geoai_task(...)`` in the managed GeoAI venv
    subprocess, forwards progress lines to ``QgsProcessingFeedback``, polls
    cooperative cancellation, and registers every run in the shared
    ``ProcessingMonitor``.
    """

    _NAME: str = ""
    _DISPLAY_NAME: str = ""
    _GROUP: str = "GeoAI"
    _GROUP_ID: str = "geoai"
    _SHORT_HELP: str = ""
    _TASK_ACTION: str = ""

    def tr(self, string: str) -> str:
        return QCoreApplication.translate("GeoAIProcessing", string)

    def name(self) -> str:
        return self._NAME

    def displayName(self) -> str:
        return self.tr(self._DISPLAY_NAME)

    def group(self) -> str:
        return self.tr(self._GROUP)

    def groupId(self) -> str:
        return self._GROUP_ID

    def shortHelpString(self) -> str:
        return self.tr(self._SHORT_HELP)

    def icon(self) -> QIcon:
        return _plugin_icon()

    def createInstance(self) -> "_BaseGeoAIAlgorithm":
        return type(self)()

    def _resolve_raster_path(
        self, parameters: Dict[str, Any], param_name: str, context: Any
    ) -> str:
        layer = self.parameterAsRasterLayer(parameters, param_name, context)
        if layer is not None and hasattr(layer, "source"):
            return _strip_layer_uri(str(layer.source()))
        if isinstance(layer, str):
            return _strip_layer_uri(layer)
        return _strip_layer_uri(self.parameterAsString(parameters, param_name, context))

    def _resolve_vector_source(
        self, parameters: Dict[str, Any], param_name: str, context: Any
    ) -> Tuple[str, Optional[str], Optional[str]]:
        layer = self.parameterAsVectorLayer(parameters, param_name, context)
        if layer is not None and hasattr(layer, "source"):
            path, layer_name, uri_subset = _parse_layer_uri(str(layer.source()))
            return path, layer_name, _extract_layer_subset(layer, uri_subset)
        if isinstance(layer, str):
            return _parse_layer_uri(layer)
        return _parse_layer_uri(self.parameterAsString(parameters, param_name, context))

    def _resolve_vector_path(
        self, parameters: Dict[str, Any], param_name: str, context: Any
    ) -> str:
        return self._resolve_vector_source(parameters, param_name, context)[0]

    def _resolve_map_layer_source(
        self, parameters: Dict[str, Any], param_name: str, context: Any
    ) -> Tuple[str, Optional[str], Optional[str]]:
        layer = self.parameterAsLayer(parameters, param_name, context)
        if layer is not None and hasattr(layer, "source"):
            path, layer_name, uri_subset = _parse_layer_uri(str(layer.source()))
            return path, layer_name, _extract_layer_subset(layer, uri_subset)
        if isinstance(layer, str):
            return _parse_layer_uri(layer)
        return _parse_layer_uri(self.parameterAsString(parameters, param_name, context))

    def _resolve_map_layer_path(
        self, parameters: Dict[str, Any], param_name: str, context: Any
    ) -> str:
        return self._resolve_map_layer_source(parameters, param_name, context)[0]

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        """Return ``(worker_action, worker_params)`` for this algorithm."""
        raise NotImplementedError

    def _format_outputs(
        self,
        result: Any,
        parameters: Dict[str, Any],
        context: Any,
    ) -> Dict[str, Any]:
        """Map worker result back to QGIS Processing output dictionary."""
        raise NotImplementedError

    def processAlgorithm(
        self,
        parameters: Dict[str, Any],
        context: Any,
        feedback: Any,
    ) -> Dict[str, Any]:
        """Execute the GeoAI algorithm via the managed worker subprocess."""
        if feedback is not None and feedback.isCanceled():
            return {}

        action, task_params = self._build_task(parameters, context)
        monitor = get_processing_monitor()
        task_id = f"processing-{self.name()}-{uuid.uuid4().hex}"
        cancel_event = threading.Event()
        done_event = threading.Event()

        def _request_cancel() -> None:
            cancel_event.set()
            if feedback is not None and hasattr(feedback, "cancel"):
                try:
                    feedback.cancel()
                except Exception:
                    pass  # nosec B110

        monitor.submit(task_id, f"Processing: {self.displayName()}")
        monitor.register_cancel_callback(task_id, _request_cancel)
        if (
            not monitor.has_cancel_callback(task_id)
            or cancel_event.is_set()
            or (feedback is not None and feedback.isCanceled())
        ):
            monitor.unregister_cancel_callback(task_id)
            monitor.cancel(task_id)
            return {}
        monitor.start(task_id)

        def _poll_feedback_cancel() -> None:
            while not done_event.wait(0.1):
                if feedback is not None:
                    try:
                        if feedback.isCanceled():
                            cancel_event.set()
                            return
                    except Exception:
                        return

        poller = threading.Thread(target=_poll_feedback_cancel, daemon=True)
        poller.start()

        def _on_progress(message: str) -> None:
            text = str(message)
            percent = _parse_progress_percent(text)
            if feedback is not None:
                try:
                    feedback.pushInfo(text)
                    if percent is not None:
                        feedback.setProgress(percent)
                except Exception:
                    pass  # nosec B110
            monitor.progress(task_id, text, percent=percent)

        try:
            result = run_geoai_task(
                action,
                task_params,
                progress_callback=_on_progress,
                cancel_event=cancel_event,
                task_id=task_id,
            )
        except Exception as exc:
            is_canceled = (
                isinstance(exc, TaskCancelledError)
                or cancel_event.is_set()
                or (feedback is not None and feedback.isCanceled())
            )
            if is_canceled:
                monitor.cancel(task_id)
                if feedback is not None and hasattr(feedback, "pushInfo"):
                    feedback.pushInfo("GeoAI task cancelled.")
                return {}
            monitor.fail(task_id, exc)
            raise QgsProcessingException(str(exc)) from exc
        finally:
            done_event.set()
            poller.join(timeout=0.5)
            monitor.unregister_cancel_callback(task_id)

        if cancel_event.is_set() or (feedback is not None and feedback.isCanceled()):
            monitor.cancel(task_id)
            return {}

        try:
            outputs = self._format_outputs(result, parameters, context)
        except Exception as exc:
            monitor.fail(task_id, exc)
            raise QgsProcessingException(str(exc)) from exc

        if feedback is not None and hasattr(feedback, "setProgress"):
            feedback.setProgress(100)
        monitor.complete(task_id)
        return outputs


class GeoAISemanticSegmentationAlgorithm(_BaseGeoAIAlgorithm):
    """Run semantic segmentation inference on a raster layer."""

    _NAME = "semantic_segmentation"
    _DISPLAY_NAME = "Semantic Segmentation"
    _GROUP = "Deep Learning"
    _GROUP_ID = "deep_learning"
    _TASK_ACTION = "semantic_segmentation"
    _SHORT_HELP = (
        "Run sliding-window semantic segmentation on an input raster using a "
        "trained PyTorch model (U-Net, DeepLabV3+, FPN, etc.) inside the "
        "managed GeoAI worker subprocess."
    )

    ARCHITECTURES = [
        "unet",
        "unetplusplus",
        "deeplabv3",
        "deeplabv3plus",
        "fpn",
        "pspnet",
        "linknet",
        "manet",
        "pan",
    ]

    INPUT = "INPUT"
    MODEL_PATH = "MODEL_PATH"
    ARCHITECTURE = "ARCHITECTURE"
    ENCODER = "ENCODER"
    NUM_CHANNELS = "NUM_CHANNELS"
    NUM_CLASSES = "NUM_CLASSES"
    WINDOW_SIZE = "WINDOW_SIZE"
    OVERLAP = "OVERLAP"
    BATCH_SIZE = "BATCH_SIZE"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(self.INPUT, self.tr("Input raster"))
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL_PATH,
                self.tr("Trained model checkpoint (.pth)"),
                behavior=_file_behavior("File"),
                fileFilter="PyTorch models (*.pth *.pt *.ckpt);;All files (*.*)",
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.ARCHITECTURE,
                self.tr("Model architecture"),
                options=self.ARCHITECTURES,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.ENCODER,
                self.tr("Encoder backbone"),
                defaultValue="resnet34",
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.NUM_CHANNELS,
                self.tr("Number of input channels"),
                type=_number_type("Integer"),
                defaultValue=3,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.NUM_CLASSES,
                self.tr("Number of classes"),
                type=_number_type("Integer"),
                defaultValue=2,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.WINDOW_SIZE,
                self.tr("Sliding window size (pixels)"),
                type=_number_type("Integer"),
                defaultValue=512,
                minValue=32,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.OVERLAP,
                self.tr("Window overlap (pixels)"),
                type=_number_type("Integer"),
                defaultValue=256,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BATCH_SIZE,
                self.tr("Batch size"),
                type=_number_type("Integer"),
                defaultValue=4,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT, self.tr("Output segmentation mask")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        arch_idx = self.parameterAsEnum(parameters, self.ARCHITECTURE, context)
        architecture = (
            self.ARCHITECTURES[arch_idx]
            if 0 <= arch_idx < len(self.ARCHITECTURES)
            else self.ARCHITECTURES[0]
        )
        window_size = self.parameterAsInt(parameters, self.WINDOW_SIZE, context)
        overlap = self.parameterAsInt(parameters, self.OVERLAP, context)
        _validate_overlap(overlap, window_size, "WINDOW_SIZE")
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        params = {
            "input_path": self._resolve_raster_path(parameters, self.INPUT, context),
            "output_path": output_path,
            "model_path": self.parameterAsFile(parameters, self.MODEL_PATH, context),
            "architecture": architecture,
            "encoder_name": self.parameterAsString(parameters, self.ENCODER, context),
            "num_channels": self.parameterAsInt(parameters, self.NUM_CHANNELS, context),
            "num_classes": self.parameterAsInt(parameters, self.NUM_CLASSES, context),
            "window_size": window_size,
            "overlap": overlap,
            "batch_size": self.parameterAsInt(parameters, self.BATCH_SIZE, context),
        }
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        output_path = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: output_path}


class GeoAIObjectDetectionAlgorithm(_BaseGeoAIAlgorithm):
    """Run Mask R-CNN object detection inference on a raster layer."""

    _NAME = "object_detection"
    _DISPLAY_NAME = "Object Detection"
    _GROUP = "Deep Learning"
    _GROUP_ID = "deep_learning"
    _TASK_ACTION = "object_detection"
    _SHORT_HELP = (
        "Detect objects on a georeferenced raster using a trained Mask R-CNN "
        "model with sliding-window inference."
    )

    INPUT = "INPUT"
    MODEL_PATH = "MODEL_PATH"
    NUM_CHANNELS = "NUM_CHANNELS"
    NUM_CLASSES = "NUM_CLASSES"
    WINDOW_SIZE = "WINDOW_SIZE"
    OVERLAP = "OVERLAP"
    CONFIDENCE_THRESHOLD = "CONFIDENCE_THRESHOLD"
    BATCH_SIZE = "BATCH_SIZE"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(self.INPUT, self.tr("Input raster"))
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL_PATH,
                self.tr("Trained model checkpoint (.pth)"),
                behavior=_file_behavior("File"),
                fileFilter="PyTorch models (*.pth *.pt *.ckpt);;All files (*.*)",
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.NUM_CHANNELS,
                self.tr("Number of input channels"),
                type=_number_type("Integer"),
                defaultValue=3,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.NUM_CLASSES,
                self.tr("Number of classes (including background)"),
                type=_number_type("Integer"),
                defaultValue=2,
                minValue=2,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.WINDOW_SIZE,
                self.tr("Sliding window size (pixels)"),
                type=_number_type("Integer"),
                defaultValue=512,
                minValue=32,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.OVERLAP,
                self.tr("Window overlap (pixels)"),
                type=_number_type("Integer"),
                defaultValue=256,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.CONFIDENCE_THRESHOLD,
                self.tr("Confidence threshold"),
                type=_number_type("Double"),
                defaultValue=0.5,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BATCH_SIZE,
                self.tr("Batch size"),
                type=_number_type("Integer"),
                defaultValue=4,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT, self.tr("Output detection mask")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        window_size = self.parameterAsInt(parameters, self.WINDOW_SIZE, context)
        overlap = self.parameterAsInt(parameters, self.OVERLAP, context)
        _validate_overlap(overlap, window_size, "WINDOW_SIZE")
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        params = {
            "input_path": self._resolve_raster_path(parameters, self.INPUT, context),
            "output_path": output_path,
            "model_path": self.parameterAsFile(parameters, self.MODEL_PATH, context),
            "num_channels": self.parameterAsInt(parameters, self.NUM_CHANNELS, context),
            "num_classes": self.parameterAsInt(parameters, self.NUM_CLASSES, context),
            "window_size": window_size,
            "overlap": overlap,
            "confidence_threshold": self.parameterAsDouble(
                parameters, self.CONFIDENCE_THRESHOLD, context
            ),
            "batch_size": self.parameterAsInt(parameters, self.BATCH_SIZE, context),
        }
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        output_path = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: output_path}


class GeoAIInstanceSegmentationAlgorithm(_BaseGeoAIAlgorithm):
    """Run Mask R-CNN instance segmentation inference on a raster layer."""

    _NAME = "instance_segmentation"
    _DISPLAY_NAME = "Instance Segmentation"
    _GROUP = "Deep Learning"
    _GROUP_ID = "deep_learning"
    _TASK_ACTION = "instance_segmentation"
    _SHORT_HELP = (
        "Perform instance-level segmentation on a georeferenced raster using "
        "a trained Mask R-CNN model, writing an instance ID raster."
    )

    INPUT = "INPUT"
    MODEL_PATH = "MODEL_PATH"
    NUM_CHANNELS = "NUM_CHANNELS"
    NUM_CLASSES = "NUM_CLASSES"
    WINDOW_SIZE = "WINDOW_SIZE"
    OVERLAP = "OVERLAP"
    CONFIDENCE_THRESHOLD = "CONFIDENCE_THRESHOLD"
    NMS_THRESHOLD = "NMS_THRESHOLD"
    BATCH_SIZE = "BATCH_SIZE"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(self.INPUT, self.tr("Input raster"))
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL_PATH,
                self.tr("Trained model checkpoint (.pth)"),
                behavior=_file_behavior("File"),
                fileFilter="PyTorch models (*.pth *.pt *.ckpt);;All files (*.*)",
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.NUM_CHANNELS,
                self.tr("Number of input channels"),
                type=_number_type("Integer"),
                defaultValue=3,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.NUM_CLASSES,
                self.tr("Number of classes (including background)"),
                type=_number_type("Integer"),
                defaultValue=2,
                minValue=2,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.WINDOW_SIZE,
                self.tr("Sliding window size (pixels)"),
                type=_number_type("Integer"),
                defaultValue=512,
                minValue=32,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.OVERLAP,
                self.tr("Window overlap (pixels)"),
                type=_number_type("Integer"),
                defaultValue=256,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.CONFIDENCE_THRESHOLD,
                self.tr("Confidence threshold"),
                type=_number_type("Double"),
                defaultValue=0.5,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.NMS_THRESHOLD,
                self.tr("NMS IoU threshold"),
                type=_number_type("Double"),
                defaultValue=0.3,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BATCH_SIZE,
                self.tr("Batch size"),
                type=_number_type("Integer"),
                defaultValue=4,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT, self.tr("Output instance ID raster")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        window_size = self.parameterAsInt(parameters, self.WINDOW_SIZE, context)
        overlap = self.parameterAsInt(parameters, self.OVERLAP, context)
        _validate_overlap(overlap, window_size, "WINDOW_SIZE")
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        params = {
            "input_path": self._resolve_raster_path(parameters, self.INPUT, context),
            "output_path": output_path,
            "model_path": self.parameterAsFile(parameters, self.MODEL_PATH, context),
            "num_channels": self.parameterAsInt(parameters, self.NUM_CHANNELS, context),
            "num_classes": self.parameterAsInt(parameters, self.NUM_CLASSES, context),
            "window_size": window_size,
            "overlap": overlap,
            "confidence_threshold": self.parameterAsDouble(
                parameters, self.CONFIDENCE_THRESHOLD, context
            ),
            "nms_threshold": self.parameterAsDouble(
                parameters, self.NMS_THRESHOLD, context
            ),
            "batch_size": self.parameterAsInt(parameters, self.BATCH_SIZE, context),
        }
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        output_path = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: output_path}


class GeoAIImageClassificationAlgorithm(_BaseGeoAIAlgorithm):
    """Classify a geospatial raster using a trained classification model."""

    _NAME = "image_classification"
    _DISPLAY_NAME = "Image Classification"
    _GROUP = "Deep Learning"
    _GROUP_ID = "deep_learning"
    _TASK_ACTION = "image_classification"
    _SHORT_HELP = (
        "Classify a geospatial raster into land-cover or thematic classes "
        "using a trained TorchGeo / PyTorch Lightning checkpoint."
    )

    INPUT = "INPUT"
    MODEL_PATH = "MODEL_PATH"
    CHIP_SIZE = "CHIP_SIZE"
    OVERLAP = "OVERLAP"
    BATCH_SIZE = "BATCH_SIZE"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(self.INPUT, self.tr("Input raster"))
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL_PATH,
                self.tr("Trained classification checkpoint (.ckpt / .pth)"),
                behavior=_file_behavior("File"),
                fileFilter="Model checkpoints (*.ckpt *.pth *.pt);;All files (*.*)",
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.CHIP_SIZE,
                self.tr("Chip size (pixels)"),
                type=_number_type("Integer"),
                defaultValue=1024,
                minValue=64,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.OVERLAP,
                self.tr("Tile overlap (pixels)"),
                type=_number_type("Integer"),
                defaultValue=256,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BATCH_SIZE,
                self.tr("Batch size"),
                type=_number_type("Integer"),
                defaultValue=4,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT, self.tr("Output classified raster")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        chip_size = self.parameterAsInt(parameters, self.CHIP_SIZE, context)
        overlap = self.parameterAsInt(parameters, self.OVERLAP, context)
        _validate_overlap(overlap, chip_size, "CHIP_SIZE")
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        params = {
            "image_path": self._resolve_raster_path(parameters, self.INPUT, context),
            "model_path": self.parameterAsFile(parameters, self.MODEL_PATH, context),
            "output_path": output_path,
            "chip_size": chip_size,
            "overlap": overlap,
            "batch_size": self.parameterAsInt(parameters, self.BATCH_SIZE, context),
        }
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        output_path = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: output_path}


class GeoAIVectorRegularizationAlgorithm(_BaseGeoAIAlgorithm):
    """Regularize building footprints or polygon edges."""

    _NAME = "regularize_buildings"
    _DISPLAY_NAME = "Regularize Building Footprints"
    _GROUP = "Vector Post-processing"
    _GROUP_ID = "vector_postprocessing"
    _TASK_ACTION = "regularize_buildings"
    _SHORT_HELP = (
        "Align polygon edges to principal parallel, perpendicular, and "
        "optional 45-degree directions to clean extracted building footprints."
    )

    INPUT = "INPUT"
    PARALLEL_THRESHOLD = "PARALLEL_THRESHOLD"
    SIMPLIFY = "SIMPLIFY"
    SIMPLIFY_TOLERANCE = "SIMPLIFY_TOLERANCE"
    ALLOW_45_DEGREE = "ALLOW_45_DEGREE"
    ALLOW_CIRCLES = "ALLOW_CIRCLES"
    CIRCLE_THRESHOLD = "CIRCLE_THRESHOLD"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT, self.tr("Input polygon vector layer")
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.PARALLEL_THRESHOLD,
                self.tr("Parallel edge threshold"),
                type=_number_type("Double"),
                defaultValue=1.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.SIMPLIFY,
                self.tr("Apply initial geometry simplification"),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.SIMPLIFY_TOLERANCE,
                self.tr("Simplification tolerance"),
                type=_number_type("Double"),
                defaultValue=0.5,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.ALLOW_45_DEGREE,
                self.tr("Allow 45-degree edges"),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.ALLOW_CIRCLES,
                self.tr("Detect and preserve circular structures"),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.CIRCLE_THRESHOLD,
                self.tr("Circle detection IoU threshold"),
                type=_number_type("Double"),
                defaultValue=0.9,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterVectorDestination(
                self.OUTPUT, self.tr("Regularized building footprints")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        input_path, layer_name, subset_sql = self._resolve_vector_source(
            parameters, self.INPUT, context
        )
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        params: Dict[str, Any] = {
            "input_path": input_path,
            "output_path": output_path,
            "parallel_threshold": self.parameterAsDouble(
                parameters, self.PARALLEL_THRESHOLD, context
            ),
            "simplify": self.parameterAsBool(parameters, self.SIMPLIFY, context),
            "simplify_tolerance": self.parameterAsDouble(
                parameters, self.SIMPLIFY_TOLERANCE, context
            ),
            "allow_45_degree": self.parameterAsBool(
                parameters, self.ALLOW_45_DEGREE, context
            ),
            "allow_circles": self.parameterAsBool(
                parameters, self.ALLOW_CIRCLES, context
            ),
            "circle_threshold": self.parameterAsDouble(
                parameters, self.CIRCLE_THRESHOLD, context
            ),
        }
        if layer_name:
            params["layer"] = layer_name
        if subset_sql:
            params["where"] = subset_sql
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        output_path = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: output_path}


class GeoAIMaskToVectorAlgorithm(_BaseGeoAIAlgorithm):
    """Convert a raster segmentation mask to vector polygons."""

    _NAME = "mask_to_vector"
    _DISPLAY_NAME = "Mask to Vector Polygons"
    _GROUP = "Vector Post-processing"
    _GROUP_ID = "vector_postprocessing"
    _TASK_ACTION = "raster_to_vector"
    _SHORT_HELP = (
        "Convert a binary or multi-class segmentation mask raster into vector "
        "polygons, with optional area filtering, simplification, or "
        "orthogonalization for buildings."
    )

    INPUT = "INPUT"
    MIN_AREA = "MIN_AREA"
    SIMPLIFY_TOLERANCE = "SIMPLIFY_TOLERANCE"
    ORTHOGONALIZE = "ORTHOGONALIZE"
    EPSILON = "EPSILON"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT, self.tr("Input segmentation mask raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_AREA,
                self.tr("Minimum polygon area"),
                type=_number_type("Double"),
                defaultValue=10.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.SIMPLIFY_TOLERANCE,
                self.tr(
                    "Simplification tolerance (0 disables; used when Orthogonalize is off)"
                ),
                type=_number_type("Double"),
                defaultValue=0.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.ORTHOGONALIZE,
                self.tr("Orthogonalize polygons (for buildings)"),
                defaultValue=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.EPSILON,
                self.tr("Orthogonalization epsilon"),
                type=_number_type("Double"),
                defaultValue=2.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterVectorDestination(
                self.OUTPUT, self.tr("Output vector polygons")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        mask_path = self._resolve_raster_path(parameters, self.INPUT, context)
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        min_area = self.parameterAsDouble(parameters, self.MIN_AREA, context)
        simplify_val = self.parameterAsDouble(
            parameters, self.SIMPLIFY_TOLERANCE, context
        )
        use_ortho = self.parameterAsBool(parameters, self.ORTHOGONALIZE, context)

        if use_ortho:
            if simplify_val > 0:
                raise QgsProcessingException(
                    "SIMPLIFY_TOLERANCE is not supported when ORTHOGONALIZE is "
                    "enabled; set SIMPLIFY_TOLERANCE to 0 and adjust EPSILON instead."
                )
            params: Dict[str, Any] = {
                "mask_path": mask_path,
                "output_path": output_path,
                "epsilon": self.parameterAsDouble(parameters, self.EPSILON, context),
                "min_area": min_area if min_area > 0 else None,
            }
            return "vectorize_mask", params

        lower = output_path.lower()
        if lower.endswith(".gpkg"):
            output_format = "gpkg"
        elif lower.endswith(".shp"):
            output_format = "shapefile"
        else:
            output_format = "geojson"

        params = {
            "mask_path": mask_path,
            "output_path": output_path,
            "min_area": min_area,
            "simplify_tolerance": simplify_val if simplify_val > 0 else None,
            "output_format": output_format,
        }
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        output_path = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: output_path}


class GeoAIExportTrainingTilesAlgorithm(_BaseGeoAIAlgorithm):
    """Export georeferenced GeoTIFF training tiles and optional labels."""

    _NAME = "export_training_tiles"
    _DISPLAY_NAME = "Export Training Tiles"
    _GROUP = "Training Data"
    _GROUP_ID = "training_data"
    _TASK_ACTION = "export_geotiff_tiles"
    _SHORT_HELP = (
        "Slice an input raster and optional vector or raster label layer into "
        "georeferenced GeoTIFF image and label chips for model training."
    )

    METADATA_FORMATS = ["PASCAL_VOC", "COCO", "YOLO"]

    INPUT_RASTER = "INPUT_RASTER"
    INPUT_LABELS = "INPUT_LABELS"
    TILE_SIZE = "TILE_SIZE"
    STRIDE = "STRIDE"
    CLASS_FIELD = "CLASS_FIELD"
    BUFFER_RADIUS = "BUFFER_RADIUS"
    SKIP_EMPTY = "SKIP_EMPTY"
    METADATA_FORMAT = "METADATA_FORMAT"
    OUTPUT_FOLDER = "OUTPUT_FOLDER"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT_RASTER, self.tr("Input raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterMapLayer(
                self.INPUT_LABELS,
                self.tr("Input labels (vector or raster, optional)"),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.TILE_SIZE,
                self.tr("Tile size (pixels)"),
                type=_number_type("Integer"),
                defaultValue=256,
                minValue=32,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.STRIDE,
                self.tr("Stride (pixels)"),
                type=_number_type("Integer"),
                defaultValue=128,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.CLASS_FIELD,
                self.tr("Class attribute field"),
                defaultValue="class",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BUFFER_RADIUS,
                self.tr("Feature buffer radius (CRS units)"),
                type=_number_type("Double"),
                defaultValue=0.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.SKIP_EMPTY,
                self.tr("Skip tiles without label features"),
                defaultValue=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.METADATA_FORMAT,
                self.tr("Metadata format"),
                options=self.METADATA_FORMATS,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT_FOLDER, self.tr("Output tiles folder")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        in_raster = self._resolve_raster_path(parameters, self.INPUT_RASTER, context)
        in_labels, labels_layer, labels_subset = self._resolve_map_layer_source(
            parameters, self.INPUT_LABELS, context
        )
        out_folder = self.parameterAsString(parameters, self.OUTPUT_FOLDER, context)
        fmt_idx = self.parameterAsEnum(parameters, self.METADATA_FORMAT, context)
        metadata_format = (
            self.METADATA_FORMATS[fmt_idx]
            if 0 <= fmt_idx < len(self.METADATA_FORMATS)
            else self.METADATA_FORMATS[0]
        )
        class_field = (
            self.parameterAsString(parameters, self.CLASS_FIELD, context) or "class"
        )
        params: Dict[str, Any] = {
            "in_raster": in_raster,
            "out_folder": out_folder,
            "in_class_data": in_labels or None,
            "tile_size": self.parameterAsInt(parameters, self.TILE_SIZE, context),
            "stride": self.parameterAsInt(parameters, self.STRIDE, context),
            "class_value_field": class_field,
            "buffer_radius": self.parameterAsDouble(
                parameters, self.BUFFER_RADIUS, context
            ),
            "skip_empty_tiles": self.parameterAsBool(
                parameters, self.SKIP_EMPTY, context
            ),
            "metadata_format": metadata_format,
        }
        if labels_layer:
            params["in_class_layer"] = labels_layer
        if labels_subset:
            params["in_class_where"] = labels_subset
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        output_dir = (
            result.get("output_dir")
            if isinstance(result, dict) and result.get("output_dir")
            else self.parameterAsString(parameters, self.OUTPUT_FOLDER, context)
        )
        return {self.OUTPUT_FOLDER: output_dir}


ALL_ALGORITHMS = (
    GeoAISemanticSegmentationAlgorithm,
    GeoAIObjectDetectionAlgorithm,
    GeoAIInstanceSegmentationAlgorithm,
    GeoAIImageClassificationAlgorithm,
    GeoAIVectorRegularizationAlgorithm,
    GeoAIMaskToVectorAlgorithm,
    GeoAIExportTrainingTilesAlgorithm,
)
