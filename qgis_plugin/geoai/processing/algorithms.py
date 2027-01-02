"""Native QGIS Processing algorithms backed by the GeoAI worker subprocess."""

from __future__ import annotations

import math
import os
import re
import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon

try:
    import qgis.core as _qgis_core
except ImportError:
    _qgis_core = None

from ..core.accuracy_utils import validate_output_paths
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

    def parameterAsLayerList(
        self, parameters: Dict[str, Any], name: str, _context: Any
    ) -> List[Any]:
        val = self._raw_param(parameters, name)
        if val is None:
            return []
        if isinstance(val, (list, tuple)):
            return list(val)
        return [val]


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
QgsProcessingParameterFileDestination = _make_param_factory(
    "QgsProcessingParameterFileDestination"
)
QgsProcessingParameterMultipleLayers = _make_param_factory(
    "QgsProcessingParameterMultipleLayers"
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


def _raster_layer_type() -> Any:
    """Resolve ``Qgis.ProcessingSourceType.TypeRaster`` across QGIS 3 and 4."""
    if _qgis_core is not None:
        qgis_cls = getattr(_qgis_core, "Qgis", None)
        proc_enum = getattr(qgis_cls, "ProcessingSourceType", None)
        if proc_enum is not None and hasattr(proc_enum, "TypeRaster"):
            return getattr(proc_enum, "TypeRaster")
        proc_enum = getattr(_qgis_core, "QgsProcessing", None)
        source_enum = getattr(proc_enum, "SourceType", None)
        if source_enum is not None and hasattr(source_enum, "TypeRaster"):
            return getattr(source_enum, "TypeRaster")
        if proc_enum is not None and hasattr(proc_enum, "TypeRaster"):
            return getattr(proc_enum, "TypeRaster")
    return 3


def _parse_optional_float(raw: str, name: str) -> Optional[float]:
    """Parse an optional numeric text parameter.

    Args:
        raw: Text entered by the user.
        name: Parameter name used in the error message.

    Returns:
        The parsed number, or None when the text is blank.

    Raises:
        QgsProcessingException: If the text is not a number.
    """
    text = raw.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise QgsProcessingException(f"{name} must be a number, got {raw!r}.") from exc


def _parse_optional_int_list(raw: str, name: str) -> Optional[List[int]]:
    """Parse an optional comma-separated list of integers.

    Args:
        raw: Text entered by the user.
        name: Parameter name used in the error message.

    Returns:
        The parsed integers, or None when the text is blank.

    Raises:
        QgsProcessingException: If an entry is not an integer.
    """
    text = raw.strip()
    if not text:
        return None
    values: List[int] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            values.append(int(token))
        except ValueError as exc:
            raise QgsProcessingException(
                f"{name} must be comma-separated integers, got {raw!r}."
            ) from exc
    return values or None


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


def _parse_layer_uri(
    source: str,
) -> Tuple[str, Optional[Union[str, int]], Optional[str]]:
    """Split a QGIS layer URI into ``(file_path, layer, subset_sql)``.

    Args:
        source: Layer source, e.g. ``data.gpkg|layername=roads``.

    Returns:
        The file path, the sublayer (its name, or its index for ``layerid=``
        sources) and the subset filter. The last two are None when absent.
    """
    if not source:
        return "", None, None
    parts = source.split("|")
    path = parts[0]
    layer_name: Optional[Union[str, int]] = None
    subset_sql: Optional[str] = None
    for part in parts[1:]:
        if part.startswith("layername=") and layer_name is None:
            value = part[len("layername=") :].strip()
            if value:
                layer_name = value
        elif part.startswith("layerid=") and layer_name is None:
            value = part[len("layerid=") :].strip()
            if value.isdigit():
                layer_name = int(value)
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


def _require_saved_layer(layer: Any) -> None:
    """Reject a layer whose QGIS state differs from the file the worker reads.

    Args:
        layer: Map layer, or a plain path or None, which are accepted as is.

    Raises:
        ValueError: If the layer is in memory only, has unsaved edits, or has a
            CRS that was assigned in QGIS but is not stored in the file.
    """
    if layer is None or isinstance(layer, str):
        return
    provider = layer.dataProvider()
    if provider is None:
        return
    if provider.name() == "memory":
        raise ValueError(
            f"'{layer.name()}' is a temporary scratch layer. Save it to a file first."
        )
    is_modified = getattr(layer, "isModified", None)
    if callable(is_modified) and is_modified():
        raise ValueError(
            f"'{layer.name()}' has unsaved edits. Save or discard them first."
        )
    if layer.crs() != provider.crs():
        raise ValueError(
            f"The CRS of '{layer.name()}' is set only in QGIS and not saved "
            "in the file."
        )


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

    def _resolve_saved_raster_path(
        self, parameters: Dict[str, Any], param_name: str, context: Any
    ) -> str:
        """Return a raster parameter's file path if QGIS and the file agree.

        Args:
            parameters: Processing parameter values.
            param_name: Name of the raster layer parameter.
            context: Processing context.

        Returns:
            The file path, or an empty string when the parameter is unset.

        Raises:
            QgsProcessingException: If the layer's QGIS state (such as a CRS
                override) is not stored in the file the worker reads.
        """
        try:
            _require_saved_layer(
                self.parameterAsRasterLayer(parameters, param_name, context)
            )
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc
        return self._resolve_raster_path(parameters, param_name, context)

    def _resolve_layer_list_paths(
        self, parameters: Dict[str, Any], param_name: str, context: Any
    ) -> List[str]:
        """Return the file paths of a multiple-layer raster parameter.

        Args:
            parameters: Processing parameter values.
            param_name: Name of the multiple-layer parameter.
            context: Processing context.

        Returns:
            File paths in the order the layers were given.

        Raises:
            QgsProcessingException: If a layer's QGIS state is not stored in
                the file the worker reads.
        """
        paths: List[str] = []
        for layer in self.parameterAsLayerList(parameters, param_name, context):
            if layer is None:
                continue
            try:
                _require_saved_layer(layer)
            except ValueError as exc:
                raise QgsProcessingException(str(exc)) from exc
            source = layer.source() if hasattr(layer, "source") else layer
            path = _strip_layer_uri(str(source))
            if path:
                paths.append(path)
        return paths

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
        registered = monitor.register_cancel_callback(task_id, _request_cancel)
        if (
            not registered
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


class GeoAIRasterAccuracyAlgorithm(_BaseGeoAIAlgorithm):
    """Evaluate a predicted classification raster against ground truth."""

    _NAME = "raster_accuracy_assessment"
    _DISPLAY_NAME = "Raster Accuracy Assessment"
    _GROUP = "Accuracy Assessment"
    _GROUP_ID = "accuracy_assessment"
    _TASK_ACTION = "compute_confusion_matrix_report"
    _SHORT_HELP = (
        "Compute pixel confusion matrix, Overall Accuracy, Cohen's Kappa, "
        "Producer's/User's Accuracy, per-class and mean IoU/F1, Boundary "
        "F1/IoU, and optional Expected Calibration Error (ECE) comparing a "
        "predicted classification raster to ground truth."
    )

    PREDICTION = "PREDICTION"
    GROUND_TRUTH = "GROUND_TRUTH"
    BAND = "BAND"
    NUM_CLASSES = "NUM_CLASSES"
    CLASS_NAMES = "CLASS_NAMES"
    IGNORE_INDEX = "IGNORE_INDEX"
    BOUNDARY_TOLERANCE = "BOUNDARY_TOLERANCE"
    PROBABILITIES = "PROBABILITIES"
    ECE_BINS = "ECE_BINS"
    OUTPUT_JSON = "OUTPUT_JSON"
    OUTPUT_CSV = "OUTPUT_CSV"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.PREDICTION, self.tr("Prediction raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.GROUND_TRUTH, self.tr("Ground-truth raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BAND,
                self.tr("Band index (1-based)"),
                type=_number_type("Integer"),
                defaultValue=1,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.NUM_CLASSES,
                self.tr("Number of classes (0 = auto-infer)"),
                type=_number_type("Integer"),
                defaultValue=0,
                minValue=0,
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.CLASS_NAMES,
                self.tr("Class names (comma-separated, optional)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.IGNORE_INDEX,
                self.tr("Ignore class index (blank = none)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BOUNDARY_TOLERANCE,
                self.tr("Boundary tolerance in pixels (-1 disables)"),
                type=_number_type("Integer"),
                defaultValue=2,
                minValue=-1,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.PROBABILITIES,
                self.tr("Probability raster for ECE (optional)"),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.ECE_BINS,
                self.tr("Number of ECE calibration bins"),
                type=_number_type("Integer"),
                defaultValue=10,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_JSON,
                self.tr("Output JSON report"),
                fileFilter="JSON files (*.json)",
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_CSV,
                self.tr("Output CSV report (optional)"),
                fileFilter="CSV files (*.csv)",
                optional=True,
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        try:
            for name in (self.PREDICTION, self.GROUND_TRUTH, self.PROBABILITIES):
                _require_saved_layer(
                    self.parameterAsRasterLayer(parameters, name, context)
                )
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc
        pred_path = self._resolve_raster_path(parameters, self.PREDICTION, context)
        gt_path = self._resolve_raster_path(parameters, self.GROUND_TRUTH, context)
        if not pred_path or not gt_path:
            raise QgsProcessingException(
                "Both PREDICTION and GROUND_TRUTH raster inputs are required."
            )
        prob_path = self._resolve_raster_path(parameters, self.PROBABILITIES, context)
        band = self.parameterAsInt(parameters, self.BAND, context)
        raw_num_classes = self.parameterAsInt(parameters, self.NUM_CLASSES, context)
        if raw_num_classes == 1:
            raise QgsProcessingException(
                "NUM_CLASSES must be 0 (auto-infer) or >= 2, got 1."
            )
        num_classes: Optional[int] = raw_num_classes if raw_num_classes >= 2 else None

        names_raw = self.parameterAsString(
            parameters, self.CLASS_NAMES, context
        ).strip()
        class_names: Optional[List[str]] = None
        if names_raw:
            class_names = [
                part.strip() for part in names_raw.split(",") if part.strip()
            ]
            if num_classes is not None and len(class_names) != num_classes:
                raise QgsProcessingException(
                    f"CLASS_NAMES count ({len(class_names)}) must match "
                    f"NUM_CLASSES ({num_classes})."
                )

        ignore_raw = self.parameterAsString(
            parameters, self.IGNORE_INDEX, context
        ).strip()
        ignore_index: Optional[int] = None
        if ignore_raw:
            try:
                ignore_index = int(ignore_raw)
            except ValueError as exc:
                raise QgsProcessingException(
                    f"IGNORE_INDEX must be an integer, got {ignore_raw!r}."
                ) from exc

        btol_raw = self.parameterAsInt(parameters, self.BOUNDARY_TOLERANCE, context)
        boundary_tolerance: Optional[int] = None if btol_raw < 0 else btol_raw
        n_bins = self.parameterAsInt(parameters, self.ECE_BINS, context)
        output_json = self.parameterAsFileOutput(parameters, self.OUTPUT_JSON, context)
        output_csv = self.parameterAsFileOutput(parameters, self.OUTPUT_CSV, context)

        try:
            validate_output_paths(
                [pred_path, gt_path, prob_path or None],
                [output_json or None, output_csv or None],
            )
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

        params: Dict[str, Any] = {
            "prediction_path": pred_path,
            "ground_truth_path": gt_path,
            "probabilities_path": prob_path or None,
            "band": band,
            "num_classes": num_classes,
            "class_names": class_names,
            "ignore_index": ignore_index,
            "boundary_tolerance": boundary_tolerance,
            "n_bins": n_bins,
            "output_json": output_json,
            "output_csv": output_csv,
        }
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        out_json = (
            result.get("output_json")
            if isinstance(result, dict) and result.get("output_json")
            else self.parameterAsFileOutput(parameters, self.OUTPUT_JSON, context)
        )
        out_csv = (
            result.get("output_csv")
            if isinstance(result, dict) and result.get("output_csv")
            else self.parameterAsFileOutput(parameters, self.OUTPUT_CSV, context)
        )
        return {self.OUTPUT_JSON: out_json, self.OUTPUT_CSV: out_csv}


class GeoAIVectorAccuracyAlgorithm(_BaseGeoAIAlgorithm):
    """Evaluate predicted vector polygons against ground-truth polygons."""

    _NAME = "vector_accuracy_assessment"
    _DISPLAY_NAME = "Vector Accuracy Assessment"
    _GROUP = "Accuracy Assessment"
    _GROUP_ID = "accuracy_assessment"
    _TASK_ACTION = "evaluate_vector_predictions"
    _SHORT_HELP = (
        "Perform 1-to-1 IoU polygon matching between predicted and ground-truth "
        "vector layers, reporting object-level Precision/Recall/F1, mean matched "
        "IoU, over/under-segmentation error, split/merge counts, Hausdorff "
        "distance, and optional TP/FP/FN diagnostic polygons."
    )

    PREDICTION = "PREDICTION"
    GROUND_TRUTH = "GROUND_TRUTH"
    IOU_THRESHOLD = "IOU_THRESHOLD"
    CLASS_FIELD = "CLASS_FIELD"
    GT_CLASS_FIELD = "GT_CLASS_FIELD"
    COMPUTE_HAUSDORFF = "COMPUTE_HAUSDORFF"
    OUTPUT_JSON = "OUTPUT_JSON"
    OUTPUT_CSV = "OUTPUT_CSV"
    OUTPUT_DIAGNOSTIC = "OUTPUT_DIAGNOSTIC"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.PREDICTION, self.tr("Prediction vector layer")
            )
        )
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.GROUND_TRUTH, self.tr("Ground-truth vector layer")
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.IOU_THRESHOLD,
                self.tr("IoU matching threshold"),
                type=_number_type("Double"),
                defaultValue=0.5,
                minValue=0.01,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.CLASS_FIELD,
                self.tr("Class attribute field (prediction or shared, optional)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.GT_CLASS_FIELD,
                self.tr(
                    "Ground-truth class attribute field "
                    "(optional; defaults to CLASS_FIELD)"
                ),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.COMPUTE_HAUSDORFF,
                self.tr("Compute Hausdorff boundary distance"),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_JSON,
                self.tr("Output JSON report"),
                fileFilter="JSON files (*.json)",
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_CSV,
                self.tr("Output CSV report (optional)"),
                fileFilter="CSV files (*.csv)",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterVectorDestination(
                self.OUTPUT_DIAGNOSTIC,
                self.tr("Output TP/FP/FN diagnostic polygons (optional)"),
                optional=True,
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        try:
            for name in (self.PREDICTION, self.GROUND_TRUTH):
                _require_saved_layer(
                    self.parameterAsVectorLayer(parameters, name, context)
                )
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc
        pred_path, pred_layer, pred_where = self._resolve_vector_source(
            parameters, self.PREDICTION, context
        )
        gt_path, gt_layer, gt_where = self._resolve_vector_source(
            parameters, self.GROUND_TRUTH, context
        )
        if not pred_path or not gt_path:
            raise QgsProcessingException(
                "Both PREDICTION and GROUND_TRUTH vector inputs are required."
            )
        iou_thr = self.parameterAsDouble(parameters, self.IOU_THRESHOLD, context)
        if not (0.0 < iou_thr <= 1.0):
            raise QgsProcessingException(
                f"IOU_THRESHOLD must be in (0, 1], got {iou_thr}."
            )

        pred_cls = self.parameterAsString(parameters, self.CLASS_FIELD, context).strip()
        gt_cls = self.parameterAsString(
            parameters, self.GT_CLASS_FIELD, context
        ).strip()
        if gt_cls and not pred_cls:
            raise QgsProcessingException(
                "GT_CLASS_FIELD cannot be set without CLASS_FIELD."
            )
        class_col: Optional[str] = None
        pred_class_col: Optional[str] = None
        gt_class_col: Optional[str] = None
        if pred_cls and gt_cls:
            pred_class_col = pred_cls
            gt_class_col = gt_cls
        elif pred_cls:
            class_col = pred_cls

        output_json = self.parameterAsFileOutput(parameters, self.OUTPUT_JSON, context)
        output_csv = self.parameterAsFileOutput(parameters, self.OUTPUT_CSV, context)
        output_diag = self.parameterAsOutputLayer(
            parameters, self.OUTPUT_DIAGNOSTIC, context
        )

        try:
            validate_output_paths(
                [pred_path, gt_path],
                [output_json or None, output_csv or None, output_diag or None],
            )
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

        params: Dict[str, Any] = {
            "pred_path": pred_path,
            "gt_path": gt_path,
            "iou_threshold": iou_thr,
            "class_col": class_col,
            "pred_class_col": pred_class_col,
            "gt_class_col": gt_class_col,
            "compute_hausdorff": self.parameterAsBool(
                parameters, self.COMPUTE_HAUSDORFF, context
            ),
            "output_json": output_json,
            "output_csv": output_csv,
            "output_diagnostic_vector": output_diag,
        }
        if pred_layer:
            params["pred_layer"] = pred_layer
        if pred_where:
            params["pred_where"] = pred_where
        if gt_layer:
            params["gt_layer"] = gt_layer
        if gt_where:
            params["gt_where"] = gt_where
        return self._TASK_ACTION, params

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        out_json = (
            result.get("output_json")
            if isinstance(result, dict) and result.get("output_json")
            else self.parameterAsFileOutput(parameters, self.OUTPUT_JSON, context)
        )
        out_csv = (
            result.get("output_csv")
            if isinstance(result, dict) and result.get("output_csv")
            else self.parameterAsFileOutput(parameters, self.OUTPUT_CSV, context)
        )
        out_diag = (
            result.get("output_diagnostic_vector")
            if isinstance(result, dict) and result.get("output_diagnostic_vector")
            else self.parameterAsOutputLayer(
                parameters, self.OUTPUT_DIAGNOSTIC, context
            )
        )
        return {
            self.OUTPUT_JSON: out_json,
            self.OUTPUT_CSV: out_csv,
            self.OUTPUT_DIAGNOSTIC: out_diag,
        }


class GeoAISARSpeckleFilterAlgorithm(_BaseGeoAIAlgorithm):
    """Apply speckle filtering (Lee, Refined Lee, median, boxcar) to SAR GeoTIFFs."""

    _NAME = "sar_speckle_filter"
    _DISPLAY_NAME = "SAR Speckle Filter"
    _GROUP = "SAR"
    _GROUP_ID = "sar"
    _TASK_ACTION = "sar_speckle_filter"
    _SHORT_HELP = (
        "Reduce multiplicative radar speckle noise in a calibrated SAR GeoTIFF "
        "using Lee, simplified 8-direction Refined Lee, median, or boxcar filtering."
    )

    METHODS = ["lee", "refined_lee", "median", "boxcar"]

    INPUT = "INPUT"
    METHOD = "METHOD"
    WINDOW_SIZE = "WINDOW_SIZE"
    ENL = "ENL"
    IS_DB = "IS_DB"
    BAND = "BAND"
    NODATA = "NODATA"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(self.INPUT, self.tr("Input SAR raster"))
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.METHOD,
                self.tr("Speckle filter method"),
                options=self.METHODS,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.WINDOW_SIZE,
                self.tr("Filter window size (odd integer >= 3)"),
                type=_number_type("Integer"),
                defaultValue=5,
                minValue=3,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.ENL,
                self.tr("Equivalent Number of Looks (ENL)"),
                type=_number_type("Double"),
                defaultValue=4.0,
                minValue=0.1,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.IS_DB,
                self.tr("Input values are in decibels (dB)"),
                defaultValue=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BAND,
                self.tr("Band index (0 = all bands)"),
                type=_number_type("Integer"),
                defaultValue=0,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.NODATA,
                self.tr("Extra NoData value (blank = raster metadata)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT, self.tr("Output filtered SAR raster")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        input_path = self._resolve_saved_raster_path(parameters, self.INPUT, context)
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        if not input_path or not output_path:
            raise QgsProcessingException("INPUT and OUTPUT paths are required.")
        try:
            validate_output_paths([input_path], [output_path])
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

        window_size = self.parameterAsInt(parameters, self.WINDOW_SIZE, context)
        if window_size < 3 or window_size % 2 == 0:
            raise QgsProcessingException(
                f"WINDOW_SIZE must be an odd integer >= 3, got {window_size}."
            )
        method_idx = self.parameterAsEnum(parameters, self.METHOD, context)
        method = (
            self.METHODS[method_idx]
            if 0 <= method_idx < len(self.METHODS)
            else self.METHODS[0]
        )
        raw_band = self.parameterAsInt(parameters, self.BAND, context)
        nodata = _parse_optional_float(
            self.parameterAsString(parameters, self.NODATA, context), "NODATA"
        )
        return self._TASK_ACTION, {
            "input_path": input_path,
            "output_path": output_path,
            "method": method,
            "window_size": window_size,
            "enl": self.parameterAsDouble(parameters, self.ENL, context),
            "is_db": self.parameterAsBool(parameters, self.IS_DB, context),
            "band": raw_band if raw_band >= 1 else None,
            "nodata": nodata,
        }

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        out = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: out}


class GeoAISARIndicesAlgorithm(_BaseGeoAIAlgorithm):
    """Compute dual-polarization SAR indices (VV/VH ratio, VH/VV, NDI, RVI)."""

    _NAME = "sar_indices"
    _DISPLAY_NAME = "SAR Dual-Pol Indices"
    _GROUP = "SAR"
    _GROUP_ID = "sar"
    _TASK_ACTION = "sar_indices"
    _SHORT_HELP = (
        "Compute dual-polarization SAR indices (vv_vh_ratio, vh_vv_ratio, ndi, "
        "or rvi) in linear power scale from separate VV/VH rasters or a "
        "multi-band GeoTIFF."
    )

    INDICES = ["vv_vh_ratio", "vh_vv_ratio", "ndi", "rvi"]

    INPUT_VV = "INPUT_VV"
    INPUT_VH = "INPUT_VH"
    INDEX = "INDEX"
    IS_DB = "IS_DB"
    VV_BAND = "VV_BAND"
    VH_BAND = "VH_BAND"
    NODATA = "NODATA"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT_VV, self.tr("Input VV (or multi-band VV+VH) raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT_VH,
                self.tr("Input VH raster (optional if multi-band)"),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.INDEX,
                self.tr("SAR index"),
                options=self.INDICES,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.IS_DB,
                self.tr("Input values are in decibels (dB)"),
                defaultValue=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.VV_BAND,
                self.tr("VV band index (1-based)"),
                type=_number_type("Integer"),
                defaultValue=1,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.VH_BAND,
                self.tr("VH band index (0 = auto)"),
                type=_number_type("Integer"),
                defaultValue=0,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.NODATA,
                self.tr("Extra NoData value (blank = raster metadata)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT, self.tr("Output SAR index raster")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        vv_path = self._resolve_saved_raster_path(parameters, self.INPUT_VV, context)
        vh_path = (
            self._resolve_saved_raster_path(parameters, self.INPUT_VH, context) or None
        )
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        if not vv_path or not output_path:
            raise QgsProcessingException("INPUT_VV and OUTPUT paths are required.")
        try:
            validate_output_paths([vv_path, vh_path], [output_path])
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

        idx = self.parameterAsEnum(parameters, self.INDEX, context)
        index_name = (
            self.INDICES[idx] if 0 <= idx < len(self.INDICES) else self.INDICES[0]
        )
        raw_vh_band = self.parameterAsInt(parameters, self.VH_BAND, context)
        nodata = _parse_optional_float(
            self.parameterAsString(parameters, self.NODATA, context), "NODATA"
        )
        return self._TASK_ACTION, {
            "vv_path": vv_path,
            "vh_path": vh_path,
            "output_path": output_path,
            "index": index_name,
            "is_db": self.parameterAsBool(parameters, self.IS_DB, context),
            "vv_band": self.parameterAsInt(parameters, self.VV_BAND, context),
            "vh_band": raw_vh_band if raw_vh_band >= 1 else None,
            "nodata": nodata,
        }

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        out = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: out}


class GeoAISARFloodDetectionAlgorithm(_BaseGeoAIAlgorithm):
    """Detect open-water and double-bounce flood extent from SAR GeoTIFFs."""

    _NAME = "sar_flood_detection"
    _DISPLAY_NAME = "SAR Flood Detection"
    _GROUP = "SAR"
    _GROUP_ID = "sar"
    _TASK_ACTION = "sar_flood_detection"
    _SHORT_HELP = (
        "Map flood extent from calibrated SAR GeoTIFFs using Otsu, split-based "
        "tiled Otsu, log-ratio, Z-score baseline, or fixed threshold, with "
        "optional hysteresis region growing, hole filling, dual-pol VV+VH "
        "fusion, double-bounce detection, DEM slope masking, permanent water "
        "exclusion, and vector polygon export."
    )

    METHODS = ["auto", "otsu", "tiled_otsu", "log_ratio", "zscore", "threshold"]
    SPECKLE_METHODS = ["lee", "refined_lee", "median", "boxcar", "none"]
    DUAL_POL_MODES = ["fused", "union", "intersection"]

    DURING_FLOOD = "DURING_FLOOD"
    PRE_FLOOD = "PRE_FLOOD"
    DURING_VH = "DURING_VH"
    PRE_VH = "PRE_VH"
    BAND = "BAND"
    VH_BAND = "VH_BAND"
    METHOD = "METHOD"
    DUAL_POL_MODE = "DUAL_POL_MODE"
    THRESHOLD = "THRESHOLD"
    GROW_THRESHOLD = "GROW_THRESHOLD"
    VH_THRESHOLD = "VH_THRESHOLD"
    VH_GROW_THRESHOLD = "VH_GROW_THRESHOLD"
    MAX_FLOOD_DB = "MAX_FLOOD_DB"
    VH_MAX_FLOOD_DB = "VH_MAX_FLOOD_DB"
    DOUBLE_BOUNCE_DB = "DOUBLE_BOUNCE_DB"
    TILE_SIZE = "TILE_SIZE"
    MIN_BIMODALITY = "MIN_BIMODALITY"
    MAX_HOLE_PIXELS = "MAX_HOLE_PIXELS"
    IS_DB = "IS_DB"
    SPECKLE_METHOD = "SPECKLE_METHOD"
    SPECKLE_WINDOW = "SPECKLE_WINDOW"
    ENL = "ENL"
    DEM = "DEM"
    MAX_SLOPE_DEG = "MAX_SLOPE_DEG"
    EXCLUDE_DEM_NODATA = "EXCLUDE_DEM_NODATA"
    PERMANENT_WATER = "PERMANENT_WATER"
    MIN_AREA_PIXELS = "MIN_AREA_PIXELS"
    NODATA = "NODATA"
    OUTPUT = "OUTPUT"
    OUTPUT_VECTOR = "OUTPUT_VECTOR"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.DURING_FLOOD, self.tr("During-flood SAR VV raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.PRE_FLOOD,
                self.tr("Pre-flood baseline SAR VV raster(s) (optional)"),
                layerType=_raster_layer_type(),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.DURING_VH,
                self.tr("During-flood SAR VH raster (optional)"),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.PRE_VH,
                self.tr("Pre-flood baseline SAR VH raster(s) (optional)"),
                layerType=_raster_layer_type(),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BAND,
                self.tr("VV band index (1-based)"),
                type=_number_type("Integer"),
                defaultValue=1,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.VH_BAND,
                self.tr("VH band index for multi-band GeoTIFF (0 = unused)"),
                type=_number_type("Integer"),
                defaultValue=0,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.METHOD,
                self.tr("Flood detection method"),
                options=self.METHODS,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.DUAL_POL_MODE,
                self.tr("Dual-polarization VV+VH fusion mode"),
                options=self.DUAL_POL_MODES,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.THRESHOLD,
                self.tr("Manual threshold (blank = auto)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.GROW_THRESHOLD,
                self.tr("Hysteresis grow threshold (blank = disabled)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.VH_THRESHOLD,
                self.tr("Manual VH threshold for union/intersection (blank = auto)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.VH_GROW_THRESHOLD,
                self.tr(
                    "VH hysteresis grow threshold for union/intersection (blank = auto)"
                ),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.MAX_FLOOD_DB,
                self.tr("Max flood VV backscatter in dB (blank = none)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.VH_MAX_FLOOD_DB,
                self.tr("Max flood VH backscatter in dB (blank = none)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.DOUBLE_BOUNCE_DB,
                self.tr("Double-bounce VV increase threshold in dB (blank = disabled)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.TILE_SIZE,
                self.tr("Tile size for tiled_otsu (pixels)"),
                type=_number_type("Integer"),
                defaultValue=256,
                minValue=16,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_BIMODALITY,
                self.tr("Minimum Ashman's D bimodality for tiled_otsu"),
                type=_number_type("Double"),
                defaultValue=2.0,
                minValue=0.1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_HOLE_PIXELS,
                self.tr("Max interior hole size to fill (pixels, 0 = disabled)"),
                type=_number_type("Integer"),
                defaultValue=0,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.IS_DB,
                self.tr("Input values are in decibels (dB)"),
                defaultValue=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.SPECKLE_METHOD,
                self.tr("Speckle filter method"),
                options=self.SPECKLE_METHODS,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.SPECKLE_WINDOW,
                self.tr("Speckle filter window size (odd integer >= 3)"),
                type=_number_type("Integer"),
                defaultValue=5,
                minValue=3,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.ENL,
                self.tr("Equivalent Number of Looks (ENL)"),
                type=_number_type("Double"),
                defaultValue=4.0,
                minValue=0.1,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.DEM,
                self.tr("Aligned DEM raster for slope masking (optional)"),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_SLOPE_DEG,
                self.tr("Maximum terrain slope (degrees)"),
                type=_number_type("Double"),
                defaultValue=10.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.EXCLUDE_DEM_NODATA,
                self.tr("Exclude pixels where the DEM slope is undefined"),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.PERMANENT_WATER,
                self.tr("Aligned permanent water mask raster (optional)"),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_AREA_PIXELS,
                self.tr("Minimum flood patch area (pixels)"),
                type=_number_type("Integer"),
                defaultValue=0,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.NODATA,
                self.tr("Extra SAR NoData value (blank = raster metadata)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT, self.tr("Output flood mask raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterVectorDestination(
                self.OUTPUT_VECTOR,
                self.tr("Output flood polygons (optional)"),
                optional=True,
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        during_path = self._resolve_saved_raster_path(
            parameters, self.DURING_FLOOD, context
        )
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        if not during_path or not output_path:
            raise QgsProcessingException("DURING_FLOOD and OUTPUT paths are required.")

        pre_paths = self._resolve_layer_list_paths(parameters, self.PRE_FLOOD, context)
        during_vh = (
            self._resolve_saved_raster_path(parameters, self.DURING_VH, context) or None
        )
        pre_vh_paths = self._resolve_layer_list_paths(parameters, self.PRE_VH, context)
        dem_path = (
            self._resolve_saved_raster_path(parameters, self.DEM, context) or None
        )
        perm_water = (
            self._resolve_saved_raster_path(parameters, self.PERMANENT_WATER, context)
            or None
        )
        output_vec = (
            self.parameterAsOutputLayer(parameters, self.OUTPUT_VECTOR, context) or None
        )

        try:
            validate_output_paths(
                [
                    during_path,
                    during_vh,
                    dem_path,
                    perm_water,
                    *pre_paths,
                    *pre_vh_paths,
                ],
                [output_path, output_vec],
            )
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

        method_idx = self.parameterAsEnum(parameters, self.METHOD, context)
        method = (
            self.METHODS[method_idx]
            if 0 <= method_idx < len(self.METHODS)
            else self.METHODS[0]
        )
        dp_idx = self.parameterAsEnum(parameters, self.DUAL_POL_MODE, context)
        dual_pol_mode = (
            self.DUAL_POL_MODES[dp_idx]
            if 0 <= dp_idx < len(self.DUAL_POL_MODES)
            else self.DUAL_POL_MODES[0]
        )
        sm_idx = self.parameterAsEnum(parameters, self.SPECKLE_METHOD, context)
        sm_raw = (
            self.SPECKLE_METHODS[sm_idx]
            if 0 <= sm_idx < len(self.SPECKLE_METHODS)
            else self.SPECKLE_METHODS[0]
        )
        speckle_method: Optional[str] = None if sm_raw == "none" else sm_raw
        raw_vh_band = self.parameterAsInt(parameters, self.VH_BAND, context)

        return self._TASK_ACTION, {
            "during_flood_path": during_path,
            "output_path": output_path,
            "pre_flood_path": pre_paths or None,
            "band": self.parameterAsInt(parameters, self.BAND, context),
            "method": method,
            "threshold": _parse_optional_float(
                self.parameterAsString(parameters, self.THRESHOLD, context), "THRESHOLD"
            ),
            "max_flood_db": _parse_optional_float(
                self.parameterAsString(parameters, self.MAX_FLOOD_DB, context),
                "MAX_FLOOD_DB",
            ),
            "is_db": self.parameterAsBool(parameters, self.IS_DB, context),
            "speckle_method": speckle_method,
            "speckle_window": self.parameterAsInt(
                parameters, self.SPECKLE_WINDOW, context
            ),
            "enl": self.parameterAsDouble(parameters, self.ENL, context),
            "dem_path": dem_path,
            "max_slope_deg": self.parameterAsDouble(
                parameters, self.MAX_SLOPE_DEG, context
            ),
            "exclude_dem_nodata": self.parameterAsBool(
                parameters, self.EXCLUDE_DEM_NODATA, context
            ),
            "permanent_water_path": perm_water,
            "min_area_pixels": self.parameterAsInt(
                parameters, self.MIN_AREA_PIXELS, context
            ),
            "vector_output_path": output_vec,
            "nodata": _parse_optional_float(
                self.parameterAsString(parameters, self.NODATA, context), "NODATA"
            ),
            "tile_size": self.parameterAsInt(parameters, self.TILE_SIZE, context),
            "min_bimodality": self.parameterAsDouble(
                parameters, self.MIN_BIMODALITY, context
            ),
            "grow_threshold": _parse_optional_float(
                self.parameterAsString(parameters, self.GROW_THRESHOLD, context),
                "GROW_THRESHOLD",
            ),
            "vh_threshold": _parse_optional_float(
                self.parameterAsString(parameters, self.VH_THRESHOLD, context),
                "VH_THRESHOLD",
            ),
            "vh_grow_threshold": _parse_optional_float(
                self.parameterAsString(parameters, self.VH_GROW_THRESHOLD, context),
                "VH_GROW_THRESHOLD",
            ),
            "max_hole_pixels": self.parameterAsInt(
                parameters, self.MAX_HOLE_PIXELS, context
            ),
            "during_vh_path": during_vh,
            "pre_vh_path": pre_vh_paths or None,
            "vh_band": raw_vh_band if raw_vh_band >= 1 else None,
            "dual_pol_mode": dual_pol_mode,
            "vh_max_flood_db": _parse_optional_float(
                self.parameterAsString(parameters, self.VH_MAX_FLOOD_DB, context),
                "VH_MAX_FLOOD_DB",
            ),
            "double_bounce_db": _parse_optional_float(
                self.parameterAsString(parameters, self.DOUBLE_BOUNCE_DB, context),
                "DOUBLE_BOUNCE_DB",
            ),
        }

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        out_raster = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        out_vec = (
            result.get("vector_output_path")
            if isinstance(result, dict) and result.get("vector_output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT_VECTOR, context)
        )
        return {self.OUTPUT: out_raster, self.OUTPUT_VECTOR: out_vec}


class GeoAITemporalGapFillAlgorithm(_BaseGeoAIAlgorithm):
    """Interpolate cloudy or NoData gaps along a multi-temporal GeoTIFF stack."""

    _NAME = "temporal_gap_fill"
    _DISPLAY_NAME = "Temporal Cloud Gap-Fill"
    _GROUP = "Time Series"
    _GROUP_ID = "time_series"
    _TASK_ACTION = "interpolate_temporal_stack"
    _SHORT_HELP = (
        "Fill cloudy or NoData pixels along an aligned multi-temporal GeoTIFF "
        "stack using linear or nearest temporal interpolation."
    )

    METHODS = ["linear", "nearest"]
    MASK_TYPES = ["cloud", "clear"]

    INPUTS = "INPUTS"
    CLOUD_MASKS = "CLOUD_MASKS"
    MASK_TYPE = "MASK_TYPE"
    METHOD = "METHOD"
    BANDS = "BANDS"
    DATES = "DATES"
    NODATA = "NODATA"
    EXTRAPOLATE = "EXTRAPOLATE"
    MAX_GAP_DAYS = "MAX_GAP_DAYS"
    SUFFIX = "SUFFIX"
    OUTPUT_DIR = "OUTPUT_DIR"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.INPUTS,
                self.tr("Input aligned temporal raster stack (>= 2 scenes)"),
                layerType=_raster_layer_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.CLOUD_MASKS,
                self.tr("Matching cloud/clear mask rasters (optional)"),
                layerType=_raster_layer_type(),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.MASK_TYPE,
                self.tr("Cloud mask interpretation"),
                options=self.MASK_TYPES,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.METHOD,
                self.tr("Temporal interpolation method"),
                options=self.METHODS,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.BANDS,
                self.tr("Band indices (comma-separated 1-based, blank = all)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.DATES,
                self.tr("Scene dates (comma-separated ISO dates, blank = auto)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.NODATA,
                self.tr("Extra NoData value (blank = raster metadata)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.EXTRAPOLATE,
                self.tr("Extrapolate edge gaps beyond first/last valid date"),
                defaultValue=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.MAX_GAP_DAYS,
                self.tr("Maximum gap duration in days (blank = unlimited)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.SUFFIX,
                self.tr("Output filename suffix"),
                defaultValue="_filled",
            )
        )
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT_DIR, self.tr("Output gap-filled folder")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        input_paths = self._resolve_layer_list_paths(parameters, self.INPUTS, context)
        if len(input_paths) < 2:
            raise QgsProcessingException(
                "INPUTS must contain at least 2 temporal raster layers."
            )
        cloud_masks = self._resolve_layer_list_paths(
            parameters, self.CLOUD_MASKS, context
        )
        if cloud_masks and len(cloud_masks) != len(input_paths):
            raise QgsProcessingException(
                f"CLOUD_MASKS count ({len(cloud_masks)}) must match INPUTS "
                f"count ({len(input_paths)})."
            )
        output_dir = self.parameterAsString(parameters, self.OUTPUT_DIR, context)
        if not output_dir:
            raise QgsProcessingException("OUTPUT_DIR is required.")

        method_idx = self.parameterAsEnum(parameters, self.METHOD, context)
        method = (
            self.METHODS[method_idx]
            if 0 <= method_idx < len(self.METHODS)
            else self.METHODS[0]
        )
        mt_idx = self.parameterAsEnum(parameters, self.MASK_TYPE, context)
        mask_type = (
            self.MASK_TYPES[mt_idx]
            if 0 <= mt_idx < len(self.MASK_TYPES)
            else self.MASK_TYPES[0]
        )
        bands = _parse_optional_int_list(
            self.parameterAsString(parameters, self.BANDS, context), "BANDS"
        )
        dates_raw = self.parameterAsString(parameters, self.DATES, context).strip()
        dates = (
            [d.strip() for d in dates_raw.split(",") if d.strip()]
            if dates_raw
            else None
        )
        if dates is not None and len(dates) != len(input_paths):
            raise QgsProcessingException(
                f"DATES count ({len(dates)}) must match INPUTS "
                f"count ({len(input_paths)})."
            )
        nodata = _parse_optional_float(
            self.parameterAsString(parameters, self.NODATA, context), "NODATA"
        )
        max_gap_days = _parse_optional_float(
            self.parameterAsString(parameters, self.MAX_GAP_DAYS, context),
            "MAX_GAP_DAYS",
        )
        suffix = self.parameterAsString(parameters, self.SUFFIX, context) or "_filled"

        return self._TASK_ACTION, {
            "input_paths": input_paths,
            "output_dir": output_dir,
            "cloud_mask_paths": cloud_masks or None,
            "mask_type": mask_type,
            "method": method,
            "bands": bands,
            "dates": dates,
            "nodata": nodata,
            "extrapolate": self.parameterAsBool(parameters, self.EXTRAPOLATE, context),
            "max_gap_days": max_gap_days,
            "suffix": suffix,
        }

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        out_dir = (
            result.get("output_dir")
            if isinstance(result, dict) and result.get("output_dir")
            else self.parameterAsString(parameters, self.OUTPUT_DIR, context)
        )
        return {self.OUTPUT_DIR: out_dir}


def _parse_optional_weights(raw: str) -> Union[str, List[float], None]:
    """Parse a preset name or comma-separated non-negative float weights."""
    text = raw.strip()
    if not text:
        return None
    if "," not in text:
        try:
            float(text)
        except ValueError:
            return text
    values: List[float] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise QgsProcessingException(
                f"WEIGHTS must be a preset name or comma-separated numbers, got {raw!r}."
            )
        try:
            val = float(token)
        except ValueError as exc:
            raise QgsProcessingException(
                f"WEIGHTS must be a preset name or comma-separated numbers, got {raw!r}."
            ) from exc
        if not math.isfinite(val) or val < 0.0:
            raise QgsProcessingException(
                f"WEIGHTS entries must be finite and non-negative, got {raw!r}."
            )
        values.append(val)
    if sum(values) <= 0.0:
        raise QgsProcessingException(f"WEIGHTS must have a positive sum, got {raw!r}.")
    return values


def _parse_optional_clip_range(raw: str) -> Optional[List[float]]:
    """Parse an optional 'min,max' clip range string."""
    text = raw.strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2 or any(not p for p in parts):
        raise QgsProcessingException(
            f"CLIP_RANGE must be 'min,max' (two numbers), got {raw!r}."
        )
    try:
        lo, hi = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise QgsProcessingException(
            f"CLIP_RANGE must be 'min,max' (two numbers), got {raw!r}."
        ) from exc
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise QgsProcessingException(f"CLIP_RANGE values must be finite, got {raw!r}.")
    if lo > hi:
        raise QgsProcessingException(
            f"CLIP_RANGE minimum must be <= maximum, got {raw!r}."
        )
    return [lo, hi]


class GeoAIPansharpenAlgorithm(_BaseGeoAIAlgorithm):
    """Fuse a multispectral raster with a higher-resolution panchromatic band."""

    _NAME = "pansharpen"
    _DISPLAY_NAME = "Pansharpen Multispectral Image"
    _GROUP = "Pansharpening"
    _GROUP_ID = "pansharpening"
    _TASK_ACTION = "pansharpen_image"
    _SHORT_HELP = (
        "Fuse a multispectral GeoTIFF with a co-registered higher-resolution "
        "panchromatic band using Gram-Schmidt, PCA, IHS (3 bands), or Brovey "
        "transform."
    )

    METHODS = ["gram_schmidt", "pca", "ihs", "brovey"]
    RESAMPLING_MODES = ["cubic", "bilinear", "nearest", "lanczos", "average"]

    MS = "MS"
    PAN = "PAN"
    METHOD = "METHOD"
    BANDS = "BANDS"
    PAN_BAND = "PAN_BAND"
    WEIGHTS = "WEIGHTS"
    RESAMPLING = "RESAMPLING"
    MATCH_HISTOGRAM = "MATCH_HISTOGRAM"
    WINDOW_SIZE = "WINDOW_SIZE"
    NODATA = "NODATA"
    OUTPUT_NODATA = "OUTPUT_NODATA"
    OUTPUT_DTYPE = "OUTPUT_DTYPE"
    CLIP_RANGE = "CLIP_RANGE"
    OUTPUT = "OUTPUT"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.MS, self.tr("Multispectral input raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.PAN, self.tr("Panchromatic input raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.METHOD,
                self.tr("Pansharpening method"),
                options=self.METHODS,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.BANDS,
                self.tr("MS band indices to fuse (1-based comma-separated, optional)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.PAN_BAND,
                self.tr("Panchromatic band index (1-based)"),
                type=_number_type("Integer"),
                defaultValue=1,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.WEIGHTS,
                self.tr(
                    "Band weights preset (e.g. landsat8_rgbn) or comma-separated floats (optional)"
                ),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.RESAMPLING,
                self.tr("MS-to-PAN resampling method"),
                options=self.RESAMPLING_MODES,
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.MATCH_HISTOGRAM,
                self.tr("Match PAN histogram (gain/offset) to MS intensity"),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.WINDOW_SIZE,
                self.tr("Window size in PAN pixels (0 = single pass)"),
                type=_number_type("Integer"),
                defaultValue=1024,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.NODATA,
                self.tr("Fallback input NoData value (blank = raster metadata)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.OUTPUT_NODATA,
                self.tr("Output NoData value (optional)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.OUTPUT_DTYPE,
                self.tr("Output dtype (e.g. float32, uint16; blank = auto)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.CLIP_RANGE,
                self.tr("Output clip range as 'min,max' (optional)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT, self.tr("Output pansharpened raster")
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        ms_path = self._resolve_saved_raster_path(parameters, self.MS, context)
        pan_path = self._resolve_saved_raster_path(parameters, self.PAN, context)
        output_path = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        if not ms_path or not pan_path or not output_path:
            raise QgsProcessingException("MS, PAN, and OUTPUT paths are required.")
        try:
            validate_output_paths([ms_path, pan_path], [output_path])
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

        method_idx = self.parameterAsEnum(parameters, self.METHOD, context)
        method = (
            self.METHODS[method_idx]
            if 0 <= method_idx < len(self.METHODS)
            else self.METHODS[0]
        )
        resamp_idx = self.parameterAsEnum(parameters, self.RESAMPLING, context)
        resampling = (
            self.RESAMPLING_MODES[resamp_idx]
            if 0 <= resamp_idx < len(self.RESAMPLING_MODES)
            else self.RESAMPLING_MODES[0]
        )
        bands = _parse_optional_int_list(
            self.parameterAsString(parameters, self.BANDS, context), "BANDS"
        )
        if bands is not None and any(b < 1 for b in bands):
            raise QgsProcessingException(f"BANDS entries must be >= 1, got {bands}.")
        if method == "ihs" and bands is not None and len(bands) != 3:
            raise QgsProcessingException(
                f"IHS pansharpening requires exactly 3 bands, got {len(bands)}."
            )
        pan_band = self.parameterAsInt(parameters, self.PAN_BAND, context)
        if pan_band < 1:
            raise QgsProcessingException(f"PAN_BAND must be >= 1, got {pan_band}.")
        raw_window = self.parameterAsInt(parameters, self.WINDOW_SIZE, context)
        if raw_window < 0:
            raise QgsProcessingException(f"WINDOW_SIZE must be >= 0, got {raw_window}.")
        weights = _parse_optional_weights(
            self.parameterAsString(parameters, self.WEIGHTS, context)
        )
        clip_range = _parse_optional_clip_range(
            self.parameterAsString(parameters, self.CLIP_RANGE, context)
        )
        output_dtype = (
            self.parameterAsString(parameters, self.OUTPUT_DTYPE, context).strip()
            or None
        )
        return self._TASK_ACTION, {
            "ms_path": ms_path,
            "pan_path": pan_path,
            "output_path": output_path,
            "method": method,
            "bands": bands,
            "pan_band": pan_band,
            "weights": weights,
            "resampling": resampling,
            "match_histogram": self.parameterAsBool(
                parameters, self.MATCH_HISTOGRAM, context
            ),
            "window_size": None if raw_window == 0 else raw_window,
            "nodata": _parse_optional_float(
                self.parameterAsString(parameters, self.NODATA, context), "NODATA"
            ),
            "output_nodata": _parse_optional_float(
                self.parameterAsString(parameters, self.OUTPUT_NODATA, context),
                "OUTPUT_NODATA",
            ),
            "output_dtype": output_dtype,
            "clip_range": clip_range,
        }

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        out = (
            result.get("output_path")
            if isinstance(result, dict) and result.get("output_path")
            else self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        )
        return {self.OUTPUT: out}


class GeoAIPansharpenEvalAlgorithm(_BaseGeoAIAlgorithm):
    """Evaluate spectral and spatial fidelity of a pansharpened raster."""

    _NAME = "evaluate_pansharpening"
    _DISPLAY_NAME = "Evaluate Pansharpening Fidelity"
    _GROUP = "Pansharpening"
    _GROUP_ID = "pansharpening"
    _TASK_ACTION = "evaluate_pansharpening"
    _SHORT_HELP = (
        "Compute Wald's protocol spectral and spatial fidelity metrics "
        "(SAM, ERGAS, RMSE, PSNR, CC, UIQI/Q, and optional SSIM) comparing a "
        "pansharpened raster against a reference multispectral raster."
    )

    FUSED = "FUSED"
    REFERENCE = "REFERENCE"
    RESOLUTION_RATIO = "RESOLUTION_RATIO"
    BANDS = "BANDS"
    DATA_RANGE = "DATA_RANGE"
    COMPUTE_SSIM = "COMPUTE_SSIM"
    OUTPUT_JSON = "OUTPUT_JSON"

    def initAlgorithm(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.FUSED, self.tr("Pansharpened (fused) raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.REFERENCE, self.tr("Reference multispectral raster")
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.RESOLUTION_RATIO,
                self.tr("MS-to-PAN resolution ratio (for ERGAS)"),
                type=_number_type("Double"),
                defaultValue=4.0,
                minValue=0.01,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.BANDS,
                self.tr("Band indices to compare (1-based comma-separated, optional)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.DATA_RANGE,
                self.tr("Dynamic range for PSNR/SSIM (blank = auto)"),
                defaultValue="",
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.COMPUTE_SSIM,
                self.tr("Compute SSIM metric"),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_JSON,
                self.tr("Output JSON metrics report"),
                fileFilter="JSON files (*.json)",
            )
        )

    def _build_task(
        self, parameters: Dict[str, Any], context: Any
    ) -> Tuple[str, Dict[str, Any]]:
        fused_path = self._resolve_saved_raster_path(parameters, self.FUSED, context)
        ref_path = self._resolve_saved_raster_path(parameters, self.REFERENCE, context)
        output_json = self.parameterAsFileOutput(parameters, self.OUTPUT_JSON, context)
        if not fused_path or not ref_path or not output_json:
            raise QgsProcessingException(
                "FUSED, REFERENCE, and OUTPUT_JSON paths are required."
            )
        try:
            validate_output_paths([fused_path, ref_path], [output_json])
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

        ratio = self.parameterAsDouble(parameters, self.RESOLUTION_RATIO, context)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise QgsProcessingException(
                f"RESOLUTION_RATIO must be finite and positive, got {ratio}."
            )
        data_range = _parse_optional_float(
            self.parameterAsString(parameters, self.DATA_RANGE, context), "DATA_RANGE"
        )
        if data_range is not None and (
            not math.isfinite(data_range) or data_range <= 0.0
        ):
            raise QgsProcessingException(
                f"DATA_RANGE must be finite and positive, got {data_range}."
            )
        bands = _parse_optional_int_list(
            self.parameterAsString(parameters, self.BANDS, context), "BANDS"
        )
        if bands is not None and any(b < 1 for b in bands):
            raise QgsProcessingException(f"BANDS entries must be >= 1, got {bands}.")
        return self._TASK_ACTION, {
            "fused_path": fused_path,
            "reference_path": ref_path,
            "resolution_ratio": ratio,
            "bands": bands,
            "data_range": data_range,
            "compute_ssim": self.parameterAsBool(
                parameters, self.COMPUTE_SSIM, context
            ),
            "output_json": output_json,
        }

    def _format_outputs(
        self, result: Any, parameters: Dict[str, Any], context: Any
    ) -> Dict[str, Any]:
        out_json = (
            result.get("output_json")
            if isinstance(result, dict) and result.get("output_json")
            else self.parameterAsFileOutput(parameters, self.OUTPUT_JSON, context)
        )
        return {self.OUTPUT_JSON: out_json}


ALL_ALGORITHMS = (
    GeoAISemanticSegmentationAlgorithm,
    GeoAIObjectDetectionAlgorithm,
    GeoAIInstanceSegmentationAlgorithm,
    GeoAIImageClassificationAlgorithm,
    GeoAIVectorRegularizationAlgorithm,
    GeoAIMaskToVectorAlgorithm,
    GeoAIExportTrainingTilesAlgorithm,
    GeoAIRasterAccuracyAlgorithm,
    GeoAIVectorAccuracyAlgorithm,
    GeoAISARSpeckleFilterAlgorithm,
    GeoAISARIndicesAlgorithm,
    GeoAISARFloodDetectionAlgorithm,
    GeoAITemporalGapFillAlgorithm,
    GeoAIPansharpenAlgorithm,
    GeoAIPansharpenEvalAlgorithm,
)
