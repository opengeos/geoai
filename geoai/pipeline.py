"""Batch processing pipeline framework for geospatial AI workflows.

This module provides a Pipeline class that chains operations (download,
preprocess, infer, postprocess, export) with parallel execution, progress
bars, YAML/JSON-based definitions, and resume-from-checkpoint support.

Example:
    >>> from geoai.pipeline import Pipeline, FunctionStep
    >>> pipe = Pipeline(
    ...     steps=[
    ...         FunctionStep("preprocess", preprocess_fn),
    ...         FunctionStep("segment", segment_fn),
    ...         FunctionStep("vectorize", vectorize_fn),
    ...     ],
    ...     max_workers=4,
    ... )
    >>> results = pipe.run(items=[{"input_path": "image.tif"}])
"""

import glob as glob_module
import hashlib
import json
import logging
import math
import numbers
import os
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .progress import tqdm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums and data classes
# ---------------------------------------------------------------------------


class ErrorPolicy(str, Enum):
    """How the pipeline handles per-item errors."""

    SKIP = "skip"
    FAIL = "fail"


class ItemStatus(str, Enum):
    """Status of a single work item in the checkpoint."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StepResult:
    """Result of running all pipeline steps on a single item.

    Attributes:
        item: The (possibly modified) work item dict.
        success: Whether all steps completed without error.
        error: Error message if a step failed, None otherwise.
        duration: Wall-clock time in seconds.
    """

    item: Dict[str, Any]
    success: bool
    error: Optional[str] = None
    duration: float = 0.0
    completed_steps: List[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Aggregate result of a full pipeline run.

    Attributes:
        completed: List of successfully processed items.
        failed: List of ``(item, error_message)`` tuples for failed items.
        skipped: List of items skipped (already checkpointed).
        total_duration: Total wall-clock time in seconds.
        checkpoint_path: Path to the checkpoint file, if any.
        dry_run: Whether this result was produced by a dry run.
        plan: Optional execution plan dictionary populated when ``dry_run=True``.
    """

    completed: List[Dict[str, Any]] = field(default_factory=list)
    failed: List[tuple] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)
    total_duration: float = 0.0
    checkpoint_path: Optional[str] = None
    dry_run: bool = False
    plan: Optional[Dict[str, Any]] = None

    @property
    def summary(self) -> Dict[str, Any]:
        """Return a summary dict of the pipeline run.

        Returns:
            Dict with counts of completed, failed, skipped, total items
            and total_duration (plus dry-run plan counts when ``dry_run=True``).
        """
        data: Dict[str, Any] = {
            "completed": len(self.completed),
            "failed": len(self.failed),
            "skipped": len(self.skipped),
            "total": len(self.completed) + len(self.failed) + len(self.skipped),
            "total_duration": round(self.total_duration, 2),
        }
        if self.dry_run:
            data["dry_run"] = True
            if self.plan is not None:
                data["planned_items"] = self.plan.get("planned_items", 0)
                data["total_step_executions"] = self.plan.get(
                    "total_step_executions", 0
                )
        return data


# ---------------------------------------------------------------------------
# Step abstractions
# ---------------------------------------------------------------------------


_SHAPEFILE_COMPANION_EXTS = frozenset(
    {".shx", ".dbf", ".prj", ".cpg", ".qix", ".sbn", ".sbx", ".idm", ".ind"}
)


def _companion_output_paths(output_path: str) -> List[str]:
    """List files a GDAL writer may touch next to ``output_path``.

    Args:
        output_path: Output file path about to be written.

    Returns:
        GDAL sidecar paths, plus any existing shapefile companions (matched
        case-insensitively) when ``output_path`` is a ``.shp`` file.
    """
    from geoai.tools._io import GDAL_SIDECAR_EXTS

    paths = [f"{output_path}{ext}" for ext in GDAL_SIDECAR_EXTS]
    parent, filename = os.path.split(output_path)
    stem, ext = os.path.splitext(filename)
    if ext.lower() == ".shp" and os.path.isdir(parent or "."):
        for entry in os.listdir(parent or "."):
            entry_stem, entry_ext = os.path.splitext(entry)
            if (
                entry_stem.lower() == stem.lower()
                and entry_ext.lower() in _SHAPEFILE_COMPANION_EXTS
            ):
                paths.append(os.path.join(parent, entry))
    return paths


def _is_inside_roots(path: str, roots: Sequence[str]) -> bool:
    """Return whether *path* resolves inside one of the resolved *roots*."""
    resolved = os.path.realpath(path)
    for root in roots:
        try:
            if os.path.commonpath([root, resolved]) == root:
                return True
        except ValueError:
            continue
    return False


# Endings of the VRT element and attribute names that hold a file reference
_VRT_REFERENCE_NAMES = ("filename", "dataset", "dsname", "datasource")


def _validate_virtual_sources(
    path: str, roots: Sequence[str], _seen: Optional[set] = None
) -> None:
    """Reject a VRT whose sources are not files inside *roots*.

    GDAL recognizes a VRT by its content rather than its extension and opens
    the files it refers to, so checking the location of the VRT is not enough.
    Other files are accepted without further checks.

    Args:
        path: Existing input file.
        roots: Resolved directories the sources must stay inside.
        _seen: Resolved VRT paths already checked, to stop on cycles.

    Raises:
        ValueError: If *path* is a VRT that cannot be parsed, or that refers to
            anything other than an existing file inside *roots*.
    """
    from xml.etree import ElementTree

    seen = _seen if _seen is not None else set()
    resolved = os.path.realpath(path)
    if resolved in seen or not os.path.isfile(resolved):
        return
    seen.add(resolved)
    with open(resolved, "rb") as src:
        # GDAL searches the header as a C string, so stop at the first NUL byte
        header = src.read(65536).split(b"\0", 1)[0]
        if b"<VRTDataset" not in header and b"<OGRVRTDataSource" not in header:
            return
        src.seek(0)
        content = src.read()

    if b"<!DOCTYPE" in content or b"<!ENTITY" in content:
        raise ValueError(f"Access denied: VRT '{path}' contains a DTD.")
    try:
        tree = ElementTree.fromstring(content)
    except (ElementTree.ParseError, ValueError, LookupError) as exc:
        raise ValueError(f"Access denied: cannot check VRT '{path}' ({exc}).") from exc

    references = []
    for element in tree.iter():
        attributes = {key.lower(): value for key, value in element.attrib.items()}
        relative = attributes.get("relativetovrt", "0").strip() == "1"
        # Geolocation arrays are named in metadata, as in key="X_DATASET"
        names = (str(element.tag), attributes.get("key", ""))
        if any(name.lower().endswith(_VRT_REFERENCE_NAMES) for name in names):
            references.append((element.text or "", relative))
        # GDAL reads an attribute the same way as a child element
        references.extend(
            (value, False)
            for key, value in attributes.items()
            if key.endswith(_VRT_REFERENCE_NAMES)
        )

    vrt_dir = os.path.dirname(resolved)
    for name, relative in references:
        name = name.strip()
        if not name:
            continue
        in_vrt_dir = os.path.join(vrt_dir, name)
        in_work_dir = os.path.abspath(name)
        source = in_vrt_dir if relative else in_work_dir
        # Connection strings, URLs and /vsi paths are not files, so they fail here
        if not os.path.isfile(source) or not all(
            _is_inside_roots(candidate, roots)
            for candidate in (in_vrt_dir, in_work_dir)
            if os.path.exists(candidate)
        ):
            raise ValueError(
                f"Access denied: VRT '{path}' refers to '{name}', which is not a "
                "file inside the allowed directories."
            )
        _validate_virtual_sources(source, roots, seen)


def _validate_output_path_containment(output_dir: str, output_path: str) -> None:
    """Reject symlink output targets or paths resolving outside ``output_dir``.

    Args:
        output_dir: Directory the output must stay inside. It may itself be a
            symlink.
        output_path: Output file path about to be written. Its sidecar files
            are checked too.

    Raises:
        ValueError: If ``output_path`` or a sidecar is a symlink or resolves
            outside ``output_dir``.
    """
    output_dir_real = os.path.realpath(output_dir)
    for path in [output_path, *_companion_output_paths(output_path)]:
        path_real = os.path.realpath(path)
        try:
            contained = (
                os.path.commonpath([output_dir_real, path_real]) == output_dir_real
            )
        except ValueError:
            contained = False
        if os.path.islink(path) or not contained:
            raise ValueError(
                f"Access denied: output path '{path}' resolves outside "
                f"output directory '{output_dir}' or is a symlink."
            )


class PipelineStep(ABC):
    """Abstract base class for pipeline steps.

    Subclass this for steps that need setup/teardown (e.g., loading a model).
    For simple transformations, use :class:`FunctionStep` instead.

    Args:
        name: Human-readable name for this step.
    """

    # Set by sandboxed callers such as ``PipelineTools``. Off by default, so
    # trusted callers can still write to absolute paths or through symlinks.
    _confine_outputs: bool = False
    # Resolved input files that a confined run must not overwrite.
    _protected_inputs: frozenset = frozenset()
    # Resolved directories a confined run may read from. When empty, a confined
    # step rejects every input it checks.
    _allowed_input_roots: Tuple[str, ...] = ()

    def __init__(self, name: str) -> None:
        """Initialize the pipeline step.

        Args:
            name: Human-readable name for this step.
        """
        self.name = name

    def _check_output_path(self, output_dir: str, output_path: str) -> None:
        """Enforce output containment when this step runs in a sandbox.

        Args:
            output_dir: Directory the output must stay inside.
            output_path: Output file path about to be written.

        Raises:
            ValueError: If the step is confined and ``output_path`` is a
                symlink, resolves outside ``output_dir``, or is a pipeline
                input.
        """
        if not self._confine_outputs:
            return
        _validate_output_path_containment(output_dir, output_path)
        if os.path.normcase(os.path.realpath(output_path)) in self._protected_inputs:
            raise ValueError(
                f"Access denied: output path '{output_path}' would overwrite an "
                "input file. Use a separate output_dir or another suffix."
            )

    def _check_input_paths(self, paths: Sequence[Any]) -> None:
        """Enforce input containment when this step runs in a sandbox.

        Args:
            paths: Files the step is about to read, such as the files it found
                by listing a directory.

        Raises:
            ValueError: If the step is confined and a path, or a source of a
                VRT, resolves outside the allowed roots.
        """
        if not self._confine_outputs:
            return
        for path in paths:
            if not _is_inside_roots(path, self._allowed_input_roots):
                raise ValueError(
                    f"Access denied: input path '{path}' resolves outside the "
                    "allowed directories."
                )
            _validate_virtual_sources(path, self._allowed_input_roots)

    def setup(self) -> None:
        """Called once before processing any items.

        Override to load models, open connections, etc.
        """

    @abstractmethod
    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single work item.

        Args:
            item: Dictionary containing work item data.

        Returns:
            The item dict, potentially with new/modified keys.
        """
        ...

    def teardown(self) -> None:
        """Called once after all items are processed.

        Override to release resources, close connections, etc.
        """

    def validate(self) -> List[str]:
        """Validate this step's configuration before running.

        Override in subclasses to return a list of configuration error strings.

        Returns:
            List of error messages (empty if configuration is valid).
        """
        return []

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


class FunctionStep(PipelineStep):
    """A pipeline step wrapping a plain callable.

    This is the simplest way to create a step — just pass a function
    that takes a dict and returns a dict.

    Args:
        name: Human-readable name for this step.
        fn: Callable that takes an item dict and returns a modified item dict.
        setup_fn: Optional callable run once before processing.
        teardown_fn: Optional callable run once after processing.

    Example:
        >>> def add_suffix(item):
        ...     base = os.path.splitext(item["input_path"])[0]
        ...     item["output_path"] = f"{base}_mask.tif"
        ...     return item
        >>> step = FunctionStep("add_suffix", add_suffix)
    """

    def __init__(
        self,
        name: str,
        fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        setup_fn: Optional[Callable[[], None]] = None,
        teardown_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        """Initialize the function step.

        Args:
            name: Human-readable name for this step.
            fn: Callable that processes an item dict.
            setup_fn: Optional callable run once before processing.
            teardown_fn: Optional callable run once after processing.
        """
        super().__init__(name)
        self._fn = fn
        self._setup_fn = setup_fn
        self._teardown_fn = teardown_fn

    def setup(self) -> None:
        """Run the optional setup function."""
        if self._setup_fn:
            self._setup_fn()

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single item using the wrapped function.

        Args:
            item: Dictionary containing work item data.

        Returns:
            The modified item dict.
        """
        return self._fn(item)

    def teardown(self) -> None:
        """Run the optional teardown function."""
        if self._teardown_fn:
            self._teardown_fn()


class GlobStep(PipelineStep):
    """Expand a directory or glob pattern into individual work items.

    Typically the first step in a pipeline. Takes a single item with an
    ``input_dir`` or ``input_pattern`` key and yields multiple items, one
    per matched file.

    Args:
        name: Step name. Defaults to ``"glob"``.
        extensions: File extensions to match. Defaults to common raster
            formats.
    """

    def __init__(
        self,
        name: str = "glob",
        extensions: Optional[List[str]] = None,
    ) -> None:
        """Initialize the glob step.

        Args:
            name: Step name.
            extensions: File extensions to match (e.g. ``[".tif", ".jp2"]``).
        """
        super().__init__(name)
        self.extensions = extensions or [".tif", ".tiff", ".jp2", ".img"]

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Pass-through (expansion happens via :meth:`expand`).

        Args:
            item: Work item dict.

        Returns:
            The item unchanged.
        """
        return item

    def expand(self, item: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Expand a single item into multiple items by globbing.

        Args:
            item: Dict with ``input_dir`` or ``input_pattern`` key.

        Returns:
            List of item dicts, one per matched file.

        Raises:
            ValueError: If the item has neither ``input_dir`` nor
                ``input_pattern``.
        """
        input_dir = item.get("input_dir")
        input_pattern = item.get("input_pattern")

        if input_pattern:
            files = sorted(glob_module.glob(input_pattern))
        elif input_dir:
            files = []
            for ext in self.extensions:
                files.extend(glob_module.glob(os.path.join(input_dir, f"*{ext}")))
            files = sorted(set(files))
        else:
            raise ValueError("Item must have 'input_dir' or 'input_pattern' key")

        items = []
        for f in files:
            new_item = dict(item)
            new_item["input_path"] = f
            new_item.pop("input_dir", None)
            new_item.pop("input_pattern", None)
            items.append(new_item)

        logger.info("GlobStep found %d files", len(items))
        return items


# ---------------------------------------------------------------------------
# Built-in domain steps
# ---------------------------------------------------------------------------


class SemanticSegmentationStep(PipelineStep):
    """Run semantic segmentation inference using an SMP model.

    Wraps :func:`geoai.train.semantic_segmentation`. Note that the
    underlying function handles model loading internally on each call.

    Args:
        name: Step name.
        model_path: Path to model weights or HuggingFace model ID.
        architecture: Model architecture (e.g. ``"unet"``).
        encoder_name: Encoder backbone name.
        num_channels: Number of input channels.
        num_classes: Number of output classes.
        window_size: Sliding window size for inference.
        overlap: Overlap between windows in pixels.
        batch_size: Batch size for inference.
        device: Torch device string. ``None`` for auto-detect.
        suffix: Suffix appended to output filenames.
    """

    def __init__(
        self,
        name: str = "semantic_segmentation",
        model_path: str = "",
        architecture: str = "unet",
        encoder_name: str = "resnet34",
        num_channels: int = 3,
        num_classes: int = 2,
        window_size: int = 512,
        overlap: int = 256,
        batch_size: int = 4,
        device: Optional[str] = None,
        suffix: str = "_mask",
    ) -> None:
        """Initialize the semantic segmentation step.

        Args:
            name: Step name.
            model_path: Path to model weights or HuggingFace model ID.
            architecture: Model architecture.
            encoder_name: Encoder backbone name.
            num_channels: Number of input channels.
            num_classes: Number of output classes.
            window_size: Sliding window size for inference.
            overlap: Overlap between windows in pixels.
            batch_size: Batch size for inference.
            device: Torch device string. ``None`` for auto-detect.
            suffix: Suffix appended to output filenames.
        """
        super().__init__(name)
        self.model_path = model_path
        self.architecture = architecture
        self.encoder_name = encoder_name
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.window_size = window_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.device = device
        self.suffix = suffix
        self._model: Any = None
        self._resolved_device: Any = None
        self._norm_kwargs: Dict[str, Any] = {}
        self._lock = threading.Lock()

    @property
    def device_str(self) -> Optional[str]:
        """Backward-compatible alias for ``device``."""
        return self.device

    @device_str.setter
    def device_str(self, value: Optional[str]) -> None:
        self.device = value

    def _has_local_model_files(self) -> bool:
        """Return True if ``model_path`` points to existing local checkpoint file(s)."""
        if isinstance(self.model_path, (list, tuple)):
            return bool(self.model_path) and all(
                isinstance(p, (str, os.PathLike)) and os.path.isfile(p)
                for p in self.model_path
            )
        return isinstance(self.model_path, (str, os.PathLike)) and os.path.isfile(
            self.model_path
        )

    def _load_cached_model(self) -> None:
        """Load and cache the segmentation model once for reuse across items."""
        import torch
        from geoai.train import (
            _load_segmentation_model,
            _resolve_inference_normalization,
        )
        from geoai.utils.device import get_device

        device = torch.device(self.device) if self.device is not None else get_device()
        norm_config = _resolve_inference_normalization(
            model_path=self.model_path,
            num_channels=self.num_channels,
        )
        norm_kwargs: Dict[str, Any] = {}
        if norm_config is not None:
            if norm_config["mode"] == "zscore":
                norm_kwargs["channel_means"] = norm_config["means"]
                norm_kwargs["channel_stds"] = norm_config["stds"]
            elif norm_config["mode"] == "minmax":
                norm_kwargs["channel_mins"] = norm_config["mins"]
                norm_kwargs["channel_maxs"] = norm_config["maxs"]

        self._model = _load_segmentation_model(
            model_path=self.model_path,
            architecture=self.architecture,
            encoder_name=self.encoder_name,
            num_channels=self.num_channels,
            num_classes=self.num_classes,
            device=device,
        )
        self._resolved_device = device
        self._norm_kwargs = norm_kwargs

    def setup(self) -> None:
        """Load the segmentation model once when local checkpoint(s) exist."""
        from geoai.train import semantic_segmentation  # noqa: F401

        with self._lock:
            if self._model is None and self._has_local_model_files():
                self._load_cached_model()

        logger.info("SemanticSegmentationStep ready (model_path=%s)", self.model_path)

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Run segmentation inference on a single file.

        Args:
            item: Must contain ``input_path`` and ``output_dir`` keys.

        Returns:
            Item with ``output_path`` key added.
        """
        input_path = item["input_path"]
        output_dir = item.get("output_dir", ".")
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}.tif")
        self._check_output_path(output_dir, output_path)

        from geoai.train import (
            semantic_inference_on_geotiff,
            semantic_inference_on_image,
            semantic_segmentation,
        )

        # Hold the lock during lazy model loading and inference on the shared
        # PyTorch model so concurrent workers do not race on shared model or
        # device state; run the non-cached fallback outside the lock.
        with self._lock:
            if self._model is None and self._has_local_model_files():
                self._load_cached_model()

            if self._model is not None:
                input_ext = os.path.splitext(input_path)[1].lower()
                is_geotiff = input_ext in (".tif", ".tiff", ".jp2", ".img")
                if is_geotiff:
                    semantic_inference_on_geotiff(
                        model=self._model,
                        geotiff_path=input_path,
                        output_path=output_path,
                        window_size=self.window_size,
                        overlap=self.overlap,
                        batch_size=self.batch_size,
                        num_channels=self.num_channels,
                        num_classes=self.num_classes,
                        device=self._resolved_device,
                        quiet=True,
                        **self._norm_kwargs,
                    )
                else:
                    semantic_inference_on_image(
                        model=self._model,
                        image_path=input_path,
                        output_path=output_path,
                        window_size=self.window_size,
                        overlap=self.overlap,
                        batch_size=self.batch_size,
                        num_channels=self.num_channels,
                        num_classes=self.num_classes,
                        device=self._resolved_device,
                        binary_output=True,
                        quiet=True,
                        **self._norm_kwargs,
                    )
                used_cached_model = True
            else:
                used_cached_model = False

        if not used_cached_model:
            kwargs: Dict[str, Any] = {}
            if self.device is not None:
                import torch

                kwargs["device"] = torch.device(self.device)

            semantic_segmentation(
                input_path=input_path,
                output_path=output_path,
                model_path=self.model_path,
                architecture=self.architecture,
                encoder_name=self.encoder_name,
                num_channels=self.num_channels,
                num_classes=self.num_classes,
                window_size=self.window_size,
                overlap=self.overlap,
                batch_size=self.batch_size,
                quiet=True,
                **kwargs,
            )

        item["output_path"] = output_path
        return item

    def teardown(self) -> None:
        """Release cached model and GPU memory."""
        self._model = None
        self._resolved_device = None
        self._norm_kwargs = {}
        try:
            from geoai.utils.device import empty_cache

            empty_cache()
        except ImportError:
            pass


class RasterToVectorStep(PipelineStep):
    """Convert raster masks to vector features.

    Wraps :func:`geoai.utils.raster.raster_to_vector`.

    Args:
        name: Step name.
        output_format: Output format extension (``".geojson"`` or
            ``".gpkg"``).
        simplify_tolerance: Geometry simplification tolerance. ``None``
            to skip simplification.
        input_key: Key in item dict for the input raster path.
        output_key: Key to store the output vector path.
    """

    def __init__(
        self,
        name: str = "raster_to_vector",
        output_format: str = ".geojson",
        simplify_tolerance: Optional[float] = None,
        input_key: str = "output_path",
        output_key: str = "vector_path",
    ) -> None:
        """Initialize the raster-to-vector step.

        Args:
            name: Step name.
            output_format: Output format extension.
            simplify_tolerance: Geometry simplification tolerance.
            input_key: Key in item dict for the input raster path.
            output_key: Key to store the output vector path.
        """
        super().__init__(name)
        self.output_format = output_format
        self.simplify_tolerance = simplify_tolerance
        self.input_key = input_key
        self.output_key = output_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a raster mask to a vector file.

        Args:
            item: Must contain the key specified by ``input_key``.

        Returns:
            Item with ``output_key`` added pointing to the vector file.
        """
        raster_path = item[self.input_key]
        base_name = os.path.splitext(os.path.basename(raster_path))[0]
        output_dir = item.get("output_dir", os.path.dirname(raster_path) or ".")
        os.makedirs(output_dir, exist_ok=True)
        vector_path = os.path.join(output_dir, f"{base_name}{self.output_format}")
        self._check_output_path(output_dir, vector_path)

        from geoai.utils.raster import raster_to_vector

        raster_to_vector(
            raster_path,
            output_path=vector_path,
            simplify_tolerance=self.simplify_tolerance,
        )

        item[self.output_key] = vector_path
        return item


class ONNXInferenceStep(PipelineStep):
    """Run ONNX geospatial inference on each item, loading the model once in setup().

    Wraps :class:`geoai.onnx.ONNXGeoModel`.

    Args:
        name: Step name.
        model_path: Path to the ``.onnx`` model file.
        task: Task name (e.g. ``"semantic-segmentation"``,
            ``"depth-estimation"``, ``"object-detection"``).
        tile_size: Tile size for tiled inference.
        overlap: Tile overlap in pixels.
        threshold: Probability threshold for binary segmentation masks.
        box_threshold: Confidence threshold for object detection.
        providers: Optional ONNX Runtime execution providers list.
        suffix: Filename suffix for output GeoTIFFs.
        input_key: Item key for input raster path.
        output_key: Item key for output raster path.
    """

    def __init__(
        self,
        name: str = "onnx_inference",
        model_path: str = "",
        task: Optional[str] = "semantic-segmentation",
        tile_size: int = 512,
        overlap: int = 64,
        threshold: float = 0.5,
        box_threshold: float = 0.3,
        providers: Optional[List[str]] = None,
        suffix: str = "_onnx",
        input_key: str = "input_path",
        output_key: str = "output_path",
    ) -> None:
        super().__init__(name)
        self.model_path = model_path
        self.task = task
        self.tile_size = tile_size
        self.overlap = overlap
        self.threshold = threshold
        self.box_threshold = box_threshold
        self.providers = providers
        self.suffix = suffix
        self.input_key = input_key
        self.output_key = output_key
        self._model: Any = None
        self._lock = threading.Lock()

    def setup(self) -> None:
        """Load the ONNX model once before processing items."""
        from geoai.onnx import ONNXGeoModel

        self._model = ONNXGeoModel(
            model_path=self.model_path,
            task=self.task,
            providers=self.providers,
            tile_size=self.tile_size,
            overlap=self.overlap,
        )
        logger.info("ONNXInferenceStep loaded model from %s", self.model_path)

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Run ONNX inference on a single work item."""
        input_path = item[self.input_key]
        output_dir = item.get("output_dir", os.path.dirname(input_path) or ".")
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}.tif")
        self._check_output_path(output_dir, output_path)

        with self._lock:
            if self._model is None:
                self.setup()
            result = self._model.predict(
                input_path,
                output_path=output_path,
                threshold=self.threshold,
                box_threshold=self.box_threshold,
            )
        if isinstance(result, dict):
            if "output_path" in result:
                item[self.output_key] = result["output_path"]
            elif os.path.exists(output_path):
                item[self.output_key] = output_path
            task_results = {
                k: v
                for k, v in result.items()
                if k in ("boxes", "scores", "labels", "class", "label", "probabilities")
            }
            if task_results:
                item["onnx_result"] = task_results
                for k, v in task_results.items():
                    item[k] = v
        elif os.path.exists(output_path):
            item[self.output_key] = output_path
        return item

    def teardown(self) -> None:
        """Release the loaded ONNX model reference."""
        self._model = None


class CanopyHeightStep(PipelineStep):
    """Run canopy height estimation on each item, loading the model once in setup().

    Wraps :class:`geoai.canopy.CanopyHeightEstimation`.

    Args:
        name: Step name.
        model_name: Canopy model variant name.
        checkpoint_path: Optional local checkpoint path.
        device: Torch device string, or ``None`` for auto-detection.
        tile_size: Tile size in pixels.
        overlap: Tile overlap in pixels.
        batch_size: Inference batch size.
        scale_factor: Height scale factor in meters.
        suffix: Filename suffix for output GeoTIFFs.
        input_key: Item key for input raster path.
        output_key: Item key for output raster path.
    """

    def __init__(
        self,
        name: str = "canopy_height",
        model_name: str = "compressed_SSLhuge",
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        tile_size: int = 256,
        overlap: int = 64,
        batch_size: int = 4,
        scale_factor: float = 10.0,
        suffix: str = "_canopy",
        input_key: str = "input_path",
        output_key: str = "output_path",
    ) -> None:
        super().__init__(name)
        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.tile_size = tile_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.scale_factor = scale_factor
        self.suffix = suffix
        self.input_key = input_key
        self.output_key = output_key
        self._model: Any = None
        self._lock = threading.Lock()

    def setup(self) -> None:
        """Load the canopy height model once before processing items."""
        from geoai.canopy import CanopyHeightEstimation

        self._model = CanopyHeightEstimation(
            model_name=self.model_name,
            checkpoint_path=self.checkpoint_path,
            device=self.device,
        )
        logger.info("CanopyHeightStep loaded model '%s'", self.model_name)

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Run canopy height prediction on a single work item."""
        input_path = item[self.input_key]
        output_dir = item.get("output_dir", os.path.dirname(input_path) or ".")
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}.tif")
        self._check_output_path(output_dir, output_path)

        with self._lock:
            if self._model is None:
                self.setup()
            self._model.predict(
                input_path=input_path,
                output_path=output_path,
                tile_size=self.tile_size,
                overlap=self.overlap,
                batch_size=self.batch_size,
                scale_factor=self.scale_factor,
            )
        item[self.output_key] = output_path
        return item

    def teardown(self) -> None:
        """Release the loaded canopy model and GPU cache."""
        self._model = None
        try:
            from geoai.utils.device import empty_cache

            empty_cache()
        except ImportError:
            pass


class CleanMaskStep(PipelineStep):
    """Post-process segmentation masks with morphological cleaning.

    Wraps :func:`geoai.tools.multiclean.clean_raster`.

    Args:
        name: Step name.
        class_values: Optional list of class IDs to clean.
        smooth_edge_size: Edge smoothing kernel width in pixels.
        min_island_size: Minimum island area in pixels.
        connectivity: Pixel connectivity (4 or 8).
        fill_nan: Whether to fill NaN/nodata pixels.
        band: 1-based band index to clean.
        suffix: Filename suffix for cleaned GeoTIFFs.
        input_key: Item key for input mask raster path.
        output_key: Item key for cleaned mask raster path.
    """

    def __init__(
        self,
        name: str = "clean_mask",
        class_values: Optional[List[int]] = None,
        smooth_edge_size: int = 2,
        min_island_size: int = 100,
        connectivity: int = 8,
        fill_nan: bool = False,
        band: int = 1,
        suffix: str = "_cleaned",
        input_key: str = "output_path",
        output_key: str = "cleaned_path",
    ) -> None:
        super().__init__(name)
        self.class_values = class_values
        self.smooth_edge_size = smooth_edge_size
        self.min_island_size = min_island_size
        self.connectivity = connectivity
        self.fill_nan = fill_nan
        self.band = band
        self.suffix = suffix
        self.input_key = input_key
        self.output_key = output_key

    def setup(self) -> None:
        """Verify the multiclean helper is importable."""
        from geoai.tools.multiclean import clean_raster  # noqa: F401

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Clean a single raster mask file."""
        raster_path = item[self.input_key]
        base_name = os.path.splitext(os.path.basename(raster_path))[0]
        output_dir = item.get("output_dir", os.path.dirname(raster_path) or ".")
        os.makedirs(output_dir, exist_ok=True)
        cleaned_path = os.path.join(output_dir, f"{base_name}{self.suffix}.tif")
        self._check_output_path(output_dir, cleaned_path)

        from geoai.tools.multiclean import clean_raster

        clean_raster(
            input_path=raster_path,
            output_path=cleaned_path,
            class_values=self.class_values,
            smooth_edge_size=self.smooth_edge_size,
            min_island_size=self.min_island_size,
            connectivity=self.connectivity,
            fill_nan=self.fill_nan,
            band=self.band,
        )
        item[self.output_key] = cleaned_path
        return item

    def validate(self) -> List[str]:
        """Validate morphological cleaning parameters."""
        errs: List[str] = []
        if self.connectivity not in (4, 8):
            errs.append(
                f"Step '{self.name}': connectivity must be 4 or 8, got {self.connectivity}"
            )
        if self.min_island_size < 0:
            errs.append(
                f"Step '{self.name}': min_island_size must be >= 0, got {self.min_island_size}"
            )
        return errs


class STACDownloadStep(PipelineStep):
    """Search and download AOI-clipped STAC assets for each item.

    Wraps :func:`geoai.download.stac_search` and
    :func:`geoai.download.stac_download_aoi` using lazy imports.

    Args:
        name: Step name.
        endpoint: STAC provider alias or custom STAC API URL.
        collection: STAC collection ID or list of collection IDs.
        assets: Optional list of asset keys to download.
        aoi: Default Area of Interest (bbox, geometry, GeoJSON, or file path).
            Can be overridden per item via ``item["aoi"]``.
        aoi_crs: CRS of ``aoi``. Defaults to ``"EPSG:4326"``.
        time_range: Optional temporal filter string or ``(start, end)`` tuple.
        query: Optional STAC query filter dictionary.
        max_items: Maximum number of STAC items to fetch.
        dst_crs: Optional destination CRS for reprojection.
        resolution: Optional output pixel resolution.
        clip_to_aoi: Whether to mask pixels outside the exact AOI polygon.
        cog: Whether to write Cloud Optimized GeoTIFFs.
        skip_existing: Skip downloading if output files already exist.
        max_workers: Concurrent asset download workers.
        sign_urls: Optional override for Planetary Computer URL signing.
        output_key: Item key storing the list of downloaded raster paths.
    """

    def __init__(
        self,
        name: str = "stac_download",
        endpoint: str = "planetary_computer",
        collection: Optional[Any] = None,
        assets: Optional[List[str]] = None,
        aoi: Optional[Any] = None,
        aoi_crs: str = "EPSG:4326",
        time_range: Optional[Any] = None,
        query: Optional[Dict[str, Any]] = None,
        max_items: int = 10,
        dst_crs: Optional[str] = None,
        resolution: Optional[float] = None,
        clip_to_aoi: bool = True,
        cog: bool = True,
        skip_existing: bool = True,
        max_workers: int = 4,
        sign_urls: Optional[bool] = None,
        output_key: str = "downloaded_paths",
    ) -> None:
        super().__init__(name)
        self.endpoint = endpoint
        self.collection = collection
        self.assets = assets
        self.aoi = aoi
        self.aoi_crs = aoi_crs
        self.time_range = time_range
        self.query = query
        self.max_items = max_items
        self.dst_crs = dst_crs
        self.resolution = resolution
        self.clip_to_aoi = clip_to_aoi
        self.cog = cog
        self.skip_existing = skip_existing
        self.max_workers = max_workers
        self.sign_urls = sign_urls
        self.output_key = output_key

    def validate(self) -> List[str]:
        """Validate STAC download configuration."""
        errs: List[str] = []
        if self.max_items is not None and self.max_items < 1:
            errs.append(
                f"Step '{self.name}': max_items must be >= 1, got {self.max_items}"
            )
        if self.max_workers < 1:
            errs.append(
                f"Step '{self.name}': max_workers must be >= 1, got {self.max_workers}"
            )
        return errs

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Search and download AOI-clipped STAC assets for one work item."""
        from geoai.download import stac_download_aoi, stac_search

        aoi = item.get("aoi", self.aoi)
        if aoi is None:
            raise ValueError(
                f"Step '{self.name}' requires 'aoi' in step config or work item."
            )
        collection = item.get("collection", self.collection)
        time_range = item.get("time_range", self.time_range)
        query = item.get("query", self.query)
        endpoint = item.get("endpoint", self.endpoint)
        output_dir = item.get("output_dir", ".")
        assets = item.get("assets", self.assets)
        stac_items = item.get("stac_items")

        if stac_items is None:
            search_kwargs: Dict[str, Any] = {
                "endpoint": endpoint,
                "collection": collection,
                "time_range": time_range,
                "query": query,
                "max_items": self.max_items,
                "sign_urls": self.sign_urls,
            }
            if isinstance(aoi, (list, tuple)) and len(aoi) == 4:
                search_kwargs["bbox"] = list(aoi)
            else:
                search_kwargs["intersects"] = aoi
            stac_items = stac_search(**search_kwargs)

        downloaded_map = stac_download_aoi(
            items=stac_items,
            aoi=aoi,
            output_dir=output_dir,
            assets=assets,
            aoi_crs=item.get("aoi_crs", self.aoi_crs),
            endpoint=endpoint,
            sign_urls=self.sign_urls,
            dst_crs=self.dst_crs,
            resolution=self.resolution,
            clip_to_aoi=self.clip_to_aoi,
            cog=self.cog,
            skip_existing=self.skip_existing,
            max_workers=self.max_workers,
        )

        flat_paths: List[str] = []
        for asset_dict in downloaded_map.values():
            flat_paths.extend(asset_dict.values())

        item[self.output_key] = flat_paths
        item["stac_downloads"] = downloaded_map
        item["input_paths"] = flat_paths
        if flat_paths and "input_path" not in item:
            item["input_path"] = flat_paths[0]
        return item


class CloudMaskStep(PipelineStep):
    """Run OmniCloudMask cloud and shadow detection on a raster.

    Wraps :func:`geoai.tools.cloudmask.predict_cloud_mask_from_raster` lazily.

    Args:
        name: Step name.
        red_band: 1-based Red band index.
        green_band: 1-based Green band index.
        nir_band: 1-based NIR band index.
        batch_size: Inference patch batch size.
        inference_device: Torch device string, or ``None`` for auto-detect.
        inference_dtype: Inference dtype (``"fp32"``, ``"fp16"``, ``"bf16"``).
        patch_size: Patch size for inference.
        export_confidence: Whether to export a confidence raster.
        model_version: Optional OmniCloudMask model version.
        suffix: Filename suffix appended to the output cloud mask raster.
        input_key: Item key for the input raster path.
        output_key: Item key for the output cloud mask path.
    """

    def __init__(
        self,
        name: str = "cloud_mask",
        red_band: int = 1,
        green_band: int = 2,
        nir_band: int = 3,
        batch_size: int = 1,
        inference_device: Optional[str] = None,
        inference_dtype: str = "fp32",
        patch_size: int = 1000,
        export_confidence: bool = False,
        model_version: Optional[int] = None,
        suffix: str = "_cloudmask",
        input_key: str = "input_path",
        output_key: str = "cloud_mask_path",
    ) -> None:
        super().__init__(name)
        self.red_band = red_band
        self.green_band = green_band
        self.nir_band = nir_band
        self.batch_size = batch_size
        self.inference_device = inference_device
        self.inference_dtype = inference_dtype
        self.patch_size = patch_size
        self.export_confidence = export_confidence
        self.model_version = model_version
        self.suffix = suffix
        self.input_key = input_key
        self.output_key = output_key

    def setup(self) -> None:
        """Verify the cloudmask helper is importable."""
        from geoai.tools.cloudmask import predict_cloud_mask_from_raster  # noqa: F401

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a cloud mask GeoTIFF for a single raster item."""
        input_path = item[self.input_key]
        output_dir = item.get("output_dir", os.path.dirname(input_path) or ".")
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}.tif")
        self._check_output_path(output_dir, output_path)
        if self.export_confidence:
            conf_base, conf_ext = os.path.splitext(output_path)
            self._check_output_path(
                output_dir, f"{conf_base}_confidence{conf_ext or '.tif'}"
            )

        from geoai.tools.cloudmask import predict_cloud_mask_from_raster

        predict_cloud_mask_from_raster(
            input_path=input_path,
            output_path=output_path,
            red_band=self.red_band,
            green_band=self.green_band,
            nir_band=self.nir_band,
            batch_size=self.batch_size,
            inference_device=self.inference_device,
            inference_dtype=self.inference_dtype,
            patch_size=self.patch_size,
            export_confidence=self.export_confidence,
            model_version=self.model_version,
        )
        item[self.output_key] = output_path
        return item


class TemporalCompositeStep(PipelineStep):
    """Create a pixel-wise temporal composite from multiple aligned rasters.

    Wraps :func:`geoai.tools.timeseries.create_temporal_composite` lazily.

    Args:
        name: Step name.
        method: Compositing method (``"median"``, ``"mean"``, ``"min"``,
            ``"max"``, ``"medoid"``).
        cloud_clear_value: Value in cloud masks indicating clear pixels.
        bands: Optional list of 1-based band indices to composite.
        nodata: Optional nodata value.
        output_filename: Output filename inside ``output_dir``.
        input_key: Item key containing the list of input raster paths.
        cloud_masks_key: Optional item key containing matching cloud mask paths.
        output_key: Item key storing the resulting composite raster path.
    """

    def __init__(
        self,
        name: str = "temporal_composite",
        method: str = "median",
        cloud_clear_value: int = 0,
        bands: Optional[List[int]] = None,
        nodata: Optional[float] = None,
        output_filename: str = "composite.tif",
        input_key: str = "input_paths",
        cloud_masks_key: str = "cloud_mask_paths",
        output_key: str = "composite_path",
    ) -> None:
        super().__init__(name)
        self.method = method
        self.cloud_clear_value = cloud_clear_value
        self.bands = bands
        self.nodata = nodata
        self.output_filename = output_filename
        self.input_key = input_key
        self.cloud_masks_key = cloud_masks_key
        self.output_key = output_key

    def validate(self) -> List[str]:
        """Validate compositing method name."""
        valid_methods = {"median", "mean", "min", "max", "medoid"}
        if self.method not in valid_methods:
            return [
                f"Step '{self.name}': method must be one of {sorted(valid_methods)}, got {self.method!r}"
            ]
        return []

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Create a temporal composite raster for an item's raster stack."""
        from geoai.tools.timeseries import create_temporal_composite

        input_paths = item[self.input_key]
        cloud_masks = item.get(self.cloud_masks_key)
        default_dir = os.path.dirname(input_paths[0]) if input_paths else "."
        output_dir = item.get("output_dir", default_dir or ".")
        os.makedirs(output_dir, exist_ok=True)
        out_name = item.get("composite_filename", self.output_filename)
        output_path = os.path.join(output_dir, out_name)
        self._check_output_path(output_dir, output_path)

        result_path = create_temporal_composite(
            input_paths=list(input_paths),
            output_path=output_path,
            method=self.method,
            cloud_masks=cloud_masks,
            cloud_clear_value=self.cloud_clear_value,
            bands=self.bands,
            nodata=self.nodata,
            verbose=False,
        )
        item[self.output_key] = result_path
        return item


_SAR_FLOOD_METRIC_KEYS = (
    "output_path",
    "vector_output_path",
    "method",
    "threshold_used",
    "flood_pixels",
    "open_water_pixels",
    "double_bounce_pixels",
    "valid_pixels",
    "flood_fraction",
    "flood_area_m2",
    "permanent_water_excluded_pixels",
    "bimodal_tiles_used",
    "dual_pol_mode",
    "vh_threshold_used",
)


def _validate_non_empty_suffix(errors: List[str], step_name: str, suffix: Any) -> None:
    """Append a validation error if ``suffix`` is empty or whitespace-only."""
    if not isinstance(suffix, str) or not suffix.strip():
        errors.append(
            f"Step '{step_name}': suffix must be non-empty "
            "to avoid overwriting input files."
        )


def _coerce_int(value: Any) -> Any:
    """Convert non-bool Integral scalars (e.g. NumPy integers) to builtin ``int``."""
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    return value


def _validate_int_param(
    errors: List[str],
    step_name: str,
    param_name: str,
    value: Any,
    min_value: Optional[int] = None,
    *,
    allow_none: bool = False,
    odd: bool = False,
) -> None:
    """Append a validation error if ``value`` is not a valid integer parameter."""
    if value is None and allow_none:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or (min_value is not None and value < min_value)
        or (odd and value % 2 == 0)
    ):
        kind = "an odd integer" if odd else "an integer"
        prefix = "None or " if allow_none else ""
        bound = f" >= {min_value}" if min_value is not None else ""
        errors.append(
            f"Step '{step_name}': {param_name} must be {prefix}{kind}{bound}, "
            f"got {value!r}"
        )


def _validate_real_param(
    errors: List[str],
    step_name: str,
    param_name: str,
    value: Any,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strict_min: bool = False,
    allow_none: bool = False,
    allow_nan: bool = False,
) -> None:
    """Append a validation error if ``value`` is not a finite real in bounds."""
    if value is None and allow_none:
        return
    if allow_nan and isinstance(value, numbers.Real) and math.isnan(float(value)):
        return
    valid = (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )
    if valid and min_value is not None:
        valid = float(value) > min_value if strict_min else float(value) >= min_value
    if valid and max_value is not None:
        valid = float(value) <= max_value
    if not valid:
        parts = ["finite"]
        if min_value is not None:
            op = ">" if strict_min else ">="
            parts.append(f"{op} {min_value}")
        if max_value is not None:
            parts.append(f"<= {max_value}")
        prefix = "None or " if allow_none else ""
        errors.append(
            f"Step '{step_name}': {param_name} must be {prefix}{' and '.join(parts)}, "
            f"got {value!r}"
        )


def _normalize_dates(dates: Any) -> Any:
    """Convert ``date``/``datetime`` entries to ISO strings.

    YAML parses unquoted dates as ``datetime.date``, and neither type can be
    written to a JSON config.

    Args:
        dates: ``None`` or a sequence of dates, ISO strings, or numbers.

    Returns:
        A list with date objects converted, or ``dates`` unchanged when it is
        not a list or tuple.
    """
    if not isinstance(dates, (list, tuple)):
        return dates
    return [d.isoformat() if isinstance(d, date) else d for d in dates]


def _validate_dates(errors: List[str], step_name: str, dates: Any) -> None:
    """Append a validation error if ``dates`` is not a valid date/offset sequence."""
    if dates is None:
        return
    if not isinstance(dates, (list, tuple)) or len(dates) == 0:
        errors.append(
            f"Step '{step_name}': dates must be None or a non-empty sequence "
            f"of datetime, ISO strings, or finite numbers, got {dates!r}"
        )
        return
    all_num = all(
        not isinstance(d, bool)
        and isinstance(d, numbers.Real)
        and math.isfinite(float(d))
        for d in dates
    )
    if all_num:
        return
    parsed_dts: List[datetime] = []
    for d in dates:
        if isinstance(d, str) and d.strip():
            try:
                parsed_dts.append(datetime.fromisoformat(d.strip()))
                continue
            except ValueError:
                pass
        errors.append(
            f"Step '{step_name}': dates must all be finite numbers "
            f"or all be datetime/ISO strings, got {dates!r}"
        )
        return
    tz_flags = {dt.tzinfo is not None for dt in parsed_dts}
    if len(tz_flags) > 1:
        errors.append(
            f"Step '{step_name}': dates must not mix naive and timezone-aware "
            f"datetimes, got {dates!r}"
        )


def _encode_date_key(val: Any) -> Any:
    """Encode dates/offsets while preserving numeric vs. calendar semantics."""
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        encoded = []
        for d in _normalize_dates(val):
            if isinstance(d, numbers.Real) and not isinstance(d, bool):
                encoded.append(["num", float(d)])
            elif isinstance(d, str):
                try:
                    encoded.append(
                        ["dt", datetime.fromisoformat(d.strip()).isoformat()]
                    )
                except ValueError:
                    encoded.append(["str", d])
            else:
                encoded.append(["str", str(d)])
        return encoded
    return [type(val).__name__, str(val)]


def _norm_path_list(val: Any) -> Any:
    """Normalize a path or sequence of paths to strings for checkpoint keys."""
    if val is None:
        return None
    if isinstance(val, (str, os.PathLike)):
        return os.fspath(val)
    return [os.fspath(p) for p in val]


def _default_item_key(item: Dict[str, Any]) -> Any:
    """Return the default checkpoint key for a work item.

    Args:
        item: Work item dict.

    Returns:
        ``input_path`` when present, otherwise a JSON string built from the
        ``input_paths`` stack or, without either key, from the whole item.
    """
    if "input_path" in item:
        return item["input_path"]
    if "input_paths" not in item:
        # e.g. AccuracyAssessmentStep items, keyed by prediction/ground truth
        return json.dumps(item, sort_keys=True, default=str, separators=(",", ":"))
    payload = {
        "input_paths": _norm_path_list(item["input_paths"]),
        "cloud_mask_paths": _norm_path_list(item.get("cloud_mask_paths")),
        "dates": _encode_date_key(item.get("dates")),
        "output_dir": _norm_path_list(item.get("output_dir")),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _paths_refer_to_same_file(dest: str, source: str) -> bool:
    """Return True if ``dest`` and ``source`` resolve to the same path or inode."""
    if os.path.normcase(os.path.realpath(dest)) == os.path.normcase(
        os.path.realpath(source)
    ):
        return True
    try:
        return (
            os.path.exists(dest)
            and os.path.exists(source)
            and os.path.samefile(dest, source)
        )
    except OSError:
        return False


def _make_temporal_item_key_fn(
    temporal_steps: Sequence["TemporalGapFillStep"],
) -> Callable[[Dict[str, Any]], Any]:
    """Build a checkpoint key function aware of configured temporal step keys."""
    key_pairs = tuple(
        dict.fromkeys((step.input_key, step.cloud_masks_key) for step in temporal_steps)
    )

    def _item_key(item: Dict[str, Any]) -> Any:
        stacks: Dict[str, Any] = {}
        masks: Dict[str, Any] = {}
        found_stack = False
        for in_key, mask_key in key_pairs:
            if in_key in item:
                found_stack = True
                stacks[in_key] = _norm_path_list(item[in_key])
            if mask_key in item:
                masks[mask_key] = _norm_path_list(item[mask_key])
        if not found_stack:
            return _default_item_key(item)
        payload = {
            "input_path": _norm_path_list(item.get("input_path")),
            "stacks": stacks,
            "masks": masks,
            "dates": _encode_date_key(item.get("dates")),
            "output_dir": _norm_path_list(item.get("output_dir")),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    return _item_key


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert values into RFC 8259 JSON-safe Python types."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            key = str(k)
            if key in out:
                raise ValueError(
                    f"Dictionary keys collide after converting to string: {key!r}."
                )
            out[key] = _to_json_safe(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _to_json_safe(obj.tolist())
    if hasattr(obj, "item") and callable(obj.item):
        return _to_json_safe(obj.item())
    return str(obj)


class TemporalGapFillStep(PipelineStep):
    """Interpolate cloudy or NoData gaps along a multi-temporal GeoTIFF stack.

    Wraps :func:`geoai.tools.timeseries.interpolate_temporal_stack` lazily.
    Items sharing an ``output_dir`` should have unique input basenames.

    Args:
        name: Step name.
        method: Interpolation method (``"linear"`` or ``"nearest"``).
        mask_type: Mask interpretation: ``"cloud"`` (values > 0 are gaps) or
            ``"clear"`` (values == 0 are gaps).
        bands: Optional list of 1-based band indices to process.
        dates: Optional scene dates (ISO strings, dates, or numeric day
            offsets). Can be overridden per item via ``item["dates"]``. Parsed
            from filenames when ``None``.
        nodata: Optional stack-wide nodata value.
        extrapolate: Fill leading/trailing gaps with the nearest observation.
        max_gap_days: Longest gap in days to interpolate across.
        suffix: Suffix appended to output filenames.
        input_key: Item key containing the list of input raster paths.
        cloud_masks_key: Optional item key containing matching mask paths.
        output_key: Item key storing the list of filled raster paths.
    """

    def __init__(
        self,
        name: str = "temporal_gap_fill",
        method: str = "linear",
        mask_type: str = "cloud",
        bands: Optional[List[int]] = None,
        dates: Optional[Sequence[Any]] = None,
        nodata: Optional[float] = None,
        extrapolate: bool = False,
        max_gap_days: Optional[float] = None,
        suffix: str = "_filled",
        input_key: str = "input_paths",
        cloud_masks_key: str = "cloud_mask_paths",
        output_key: str = "filled_paths",
    ) -> None:
        super().__init__(name)
        self.method = method
        self.mask_type = mask_type
        self.bands = bands
        self.dates = _normalize_dates(dates)
        self.nodata = nodata
        self.extrapolate = extrapolate
        self.max_gap_days = max_gap_days
        self.suffix = suffix
        self.input_key = input_key
        self.cloud_masks_key = cloud_masks_key
        self.output_key = output_key

    def validate(self) -> List[str]:
        """Validate interpolation and mask interpretation options."""
        errors: List[str] = []
        valid_methods = {"linear", "nearest"}
        if self.method not in valid_methods:
            errors.append(
                f"Step '{self.name}': method must be one of "
                f"{sorted(valid_methods)}, got {self.method!r}"
            )
        valid_masks = {"cloud", "clear"}
        if self.mask_type not in valid_masks:
            errors.append(
                f"Step '{self.name}': mask_type must be one of "
                f"{sorted(valid_masks)}, got {self.mask_type!r}"
            )
        _validate_non_empty_suffix(errors, self.name, self.suffix)
        if self.bands is not None:
            if (
                not isinstance(self.bands, (list, tuple))
                or len(self.bands) == 0
                or any(
                    isinstance(b, bool) or not isinstance(b, numbers.Integral) or b < 1
                    for b in self.bands
                )
            ):
                errors.append(
                    f"Step '{self.name}': bands must be None or a non-empty sequence "
                    f"of integers >= 1, got {self.bands!r}"
                )
        _validate_dates(errors, self.name, self.dates)
        _validate_real_param(
            errors,
            self.name,
            "max_gap_days",
            self.max_gap_days,
            min_value=0.0,
            strict_min=True,
            allow_none=True,
        )
        _validate_real_param(
            errors,
            self.name,
            "nodata",
            self.nodata,
            allow_none=True,
            allow_nan=True,
        )
        return errors

    def setup(self) -> None:
        """Verify the temporal interpolation helper is importable."""
        from geoai.tools.timeseries import interpolate_temporal_stack  # noqa: F401

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Gap-fill an item's aligned temporal raster stack."""
        from geoai.tools.timeseries import interpolate_temporal_stack

        raw_inputs = item[self.input_key]
        if isinstance(raw_inputs, (str, bytes, os.PathLike)):
            raise TypeError(
                f"Step '{self.name}': '{self.input_key}' must be a sequence of "
                f"file paths, not {type(raw_inputs).__name__}."
            )
        input_paths = list(raw_inputs)
        default_dir = os.path.dirname(input_paths[0]) if input_paths else "."
        output_dir = item.get("output_dir") or default_dir or "."
        os.makedirs(output_dir, exist_ok=True)
        cloud_masks = item.get(self.cloud_masks_key)
        if cloud_masks is not None:
            if isinstance(cloud_masks, (str, bytes, os.PathLike)):
                raise TypeError(
                    f"Step '{self.name}': '{self.cloud_masks_key}' must be a sequence "
                    f"of file paths, not {type(cloud_masks).__name__}."
                )
            cloud_masks = list(cloud_masks)
        dates = item.get("dates")
        if dates is None:
            dates = self.dates

        # The helper rejects overwriting inputs and disambiguates duplicate stems
        filled_paths = interpolate_temporal_stack(
            input_paths=input_paths,
            output_dir=output_dir,
            dates=_normalize_dates(dates),
            cloud_mask_paths=cloud_masks,
            mask_type=self.mask_type,
            method=self.method,
            bands=self.bands,
            nodata=self.nodata,
            extrapolate=self.extrapolate,
            max_gap_days=self.max_gap_days,
            suffix=self.suffix,
            verbose=False,
        )
        item[self.output_key] = list(filled_paths)
        return item


class SpeckleFilterStep(PipelineStep):
    """Apply radar speckle filtering to a SAR GeoTIFF.

    Wraps :func:`geoai.tools.sar.speckle_filter` lazily. Items sharing an
    ``output_dir`` should have unique input basenames.

    Args:
        name: Step name.
        method: Filter (``"lee"``, ``"refined_lee"``, ``"median"``,
            ``"boxcar"``).
        window_size: Odd filter window size in pixels, at least 3.
        enl: Equivalent number of looks for the Lee filters.
        nodata: Optional extra nodata value.
        is_db: Whether the input is already in decibels.
        band: Optional 1-based band to filter. All bands when ``None``.
        suffix: Suffix appended to output filenames.
        input_key: Item key for the input raster path.
        output_key: Item key for the filtered raster path.
    """

    def __init__(
        self,
        name: str = "speckle_filter",
        method: str = "lee",
        window_size: int = 5,
        enl: float = 4.0,
        nodata: Optional[float] = None,
        is_db: bool = False,
        band: Optional[int] = None,
        suffix: str = "_filtered",
        input_key: str = "input_path",
        output_key: str = "filtered_path",
    ) -> None:
        super().__init__(name)
        self.method = method
        self.window_size = _coerce_int(window_size)
        self.enl = enl
        self.nodata = nodata
        self.is_db = is_db
        self.band = _coerce_int(band)
        self.suffix = suffix
        self.input_key = input_key
        self.output_key = output_key

    def validate(self) -> List[str]:
        """Validate speckle filter method, window size, and ENL."""
        errors: List[str] = []
        valid_methods = {"lee", "refined_lee", "median", "boxcar"}
        if self.method not in valid_methods:
            errors.append(
                f"Step '{self.name}': method must be one of "
                f"{sorted(valid_methods)}, got {self.method!r}"
            )
        _validate_int_param(
            errors, self.name, "window_size", self.window_size, 3, odd=True
        )
        _validate_real_param(
            errors, self.name, "enl", self.enl, min_value=0.0, strict_min=True
        )
        _validate_int_param(errors, self.name, "band", self.band, 1, allow_none=True)
        _validate_real_param(
            errors,
            self.name,
            "nodata",
            self.nodata,
            allow_none=True,
            allow_nan=True,
        )
        _validate_non_empty_suffix(errors, self.name, self.suffix)
        return errors

    def setup(self) -> None:
        """Verify the SAR speckle filter helper is importable."""
        from geoai.tools.sar import speckle_filter  # noqa: F401

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Write a speckle-filtered SAR GeoTIFF for a single item."""
        input_path = item[self.input_key]
        output_dir = item.get("output_dir") or os.path.dirname(input_path) or "."
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}.tif")
        self._check_output_path(output_dir, output_path)
        if _paths_refer_to_same_file(output_path, input_path):
            raise ValueError(
                f"Speckle output '{output_path}' would overwrite the input raster."
            )

        from geoai.tools.sar import speckle_filter

        result_path = speckle_filter(
            image=input_path,
            method=self.method,
            window_size=self.window_size,
            enl=self.enl,
            nodata=self.nodata,
            is_db=self.is_db,
            band=self.band,
            output_path=output_path,
        )
        item[self.output_key] = str(result_path)
        return item


class SARFloodStep(PipelineStep):
    """Detect open-water and optional double-bounce flood extent from SAR GeoTIFFs.

    Wraps :func:`geoai.tools.sar.detect_sar_flood` lazily. Items sharing an
    ``output_dir`` should have unique input basenames. When checkpointing items
    that share ``input_path`` with different auxiliary inputs or
    ``output_dir``, pass a custom ``item_key_fn`` to :class:`Pipeline`.

    Args:
        name: Step name.
        band: 1-based co-pol (typically VV) band.
        method: Detection method (``"auto"``, ``"otsu"``, ``"tiled_otsu"``,
            ``"log_ratio"``, ``"zscore"``, ``"threshold"``).
        threshold: Optional threshold in dB, or standard deviations for
            ``"zscore"``.
        max_flood_db: Optional upper dB cap on during-flood VV backscatter.
        is_db: Whether the inputs are already in decibels.
        speckle_method: Speckle filter applied first, or ``None`` to skip it
            (e.g. after :class:`SpeckleFilterStep`).
        speckle_window: Odd speckle window size in pixels, at least 3.
        enl: Equivalent number of looks for the Lee filters.
        max_slope_deg: Maximum slope in degrees when a DEM is provided.
        exclude_dem_nodata: Exclude pixels where the DEM slope is undefined.
        min_area_pixels: Minimum flood patch size in pixels.
        nodata: Optional extra nodata value for the SAR inputs.
        tile_size: Tile size in pixels for ``"tiled_otsu"``, at least 16.
        min_bimodality: Minimum Ashman's D for a tile in ``"tiled_otsu"``.
        grow_threshold: Optional relaxed threshold for region growing.
        max_hole_pixels: Largest interior hole to fill, in pixels.
        vh_band: Optional 1-based VH band.
        dual_pol_mode: How to combine VV and VH (``"fused"``, ``"union"``,
            ``"intersection"``).
        vh_threshold: VH threshold for ``"union"`` and ``"intersection"``.
        vh_grow_threshold: VH region-growing threshold for the same modes.
        vh_max_flood_db: Optional upper dB cap on during-flood VH backscatter.
        double_bounce_db: Optional VV increase in dB marking double-bounce
            flooding. Requires a pre-flood scene.
        export_vector: Also write the flood polygons as a GeoPackage.
        suffix: Suffix appended to output filenames.
        input_key: Item key for the during-flood raster path.
        pre_flood_key: Optional item key for the pre-flood path or paths.
        during_vh_key: Optional item key for the during-flood VH path.
        pre_vh_key: Optional item key for the pre-flood VH path or paths.
        dem_key: Optional item key for the DEM path.
        permanent_water_key: Optional item key for the permanent water mask.
        output_key: Item key for the flood mask path.
        vector_output_key: Item key for the flood polygon path.
        metrics_key: Item key for the flood metrics dict.
    """

    def __init__(
        self,
        name: str = "sar_flood",
        band: int = 1,
        method: str = "auto",
        threshold: Optional[float] = None,
        max_flood_db: Optional[float] = None,
        is_db: bool = False,
        speckle_method: Optional[str] = "lee",
        speckle_window: int = 5,
        enl: float = 4.0,
        max_slope_deg: float = 10.0,
        exclude_dem_nodata: bool = True,
        min_area_pixels: int = 0,
        nodata: Optional[float] = None,
        tile_size: int = 256,
        min_bimodality: float = 2.0,
        grow_threshold: Optional[float] = None,
        max_hole_pixels: int = 0,
        vh_band: Optional[int] = None,
        dual_pol_mode: str = "fused",
        vh_threshold: Optional[float] = None,
        vh_grow_threshold: Optional[float] = None,
        vh_max_flood_db: Optional[float] = None,
        double_bounce_db: Optional[float] = None,
        export_vector: bool = False,
        suffix: str = "_flood",
        input_key: str = "input_path",
        pre_flood_key: str = "pre_flood_path",
        during_vh_key: str = "during_vh_path",
        pre_vh_key: str = "pre_vh_path",
        dem_key: str = "dem_path",
        permanent_water_key: str = "permanent_water_path",
        output_key: str = "flood_mask_path",
        vector_output_key: str = "flood_vector_path",
        metrics_key: str = "flood_metrics",
    ) -> None:
        super().__init__(name)
        self.band = _coerce_int(band)
        self.method = method
        self.threshold = threshold
        self.max_flood_db = max_flood_db
        self.is_db = is_db
        self.speckle_method = speckle_method
        self.speckle_window = _coerce_int(speckle_window)
        self.enl = enl
        self.max_slope_deg = max_slope_deg
        self.exclude_dem_nodata = exclude_dem_nodata
        self.min_area_pixels = _coerce_int(min_area_pixels)
        self.nodata = nodata
        self.tile_size = _coerce_int(tile_size)
        self.min_bimodality = min_bimodality
        self.grow_threshold = grow_threshold
        self.max_hole_pixels = _coerce_int(max_hole_pixels)
        self.vh_band = _coerce_int(vh_band)
        self.dual_pol_mode = dual_pol_mode
        self.vh_threshold = vh_threshold
        self.vh_grow_threshold = vh_grow_threshold
        self.vh_max_flood_db = vh_max_flood_db
        self.double_bounce_db = double_bounce_db
        self.export_vector = export_vector
        self.suffix = suffix
        self.input_key = input_key
        self.pre_flood_key = pre_flood_key
        self.during_vh_key = during_vh_key
        self.pre_vh_key = pre_vh_key
        self.dem_key = dem_key
        self.permanent_water_key = permanent_water_key
        self.output_key = output_key
        self.vector_output_key = vector_output_key
        self.metrics_key = metrics_key

    def validate(self) -> List[str]:
        """Validate SAR flood detection method and dual-pol mode."""
        errors: List[str] = []
        valid_methods = {
            "auto",
            "otsu",
            "tiled_otsu",
            "log_ratio",
            "zscore",
            "threshold",
        }
        if self.method not in valid_methods:
            errors.append(
                f"Step '{self.name}': method must be one of "
                f"{sorted(valid_methods)}, got {self.method!r}"
            )
        valid_dp = {"fused", "union", "intersection"}
        if self.dual_pol_mode not in valid_dp:
            errors.append(
                f"Step '{self.name}': dual_pol_mode must be one of "
                f"{sorted(valid_dp)}, got {self.dual_pol_mode!r}"
            )
        valid_speckle = {"lee", "refined_lee", "median", "boxcar"}
        if self.speckle_method is not None and self.speckle_method not in valid_speckle:
            errors.append(
                f"Step '{self.name}': speckle_method must be None or one of "
                f"{sorted(valid_speckle)}, got {self.speckle_method!r}"
            )
        if self.speckle_method is not None:
            _validate_int_param(
                errors, self.name, "speckle_window", self.speckle_window, 3, odd=True
            )
            _validate_real_param(
                errors, self.name, "enl", self.enl, min_value=0.0, strict_min=True
            )
        _validate_int_param(errors, self.name, "tile_size", self.tile_size, 16)
        _validate_int_param(
            errors, self.name, "min_area_pixels", self.min_area_pixels, 0
        )
        _validate_int_param(
            errors, self.name, "max_hole_pixels", self.max_hole_pixels, 0
        )
        _validate_int_param(errors, self.name, "band", self.band, 1)
        _validate_int_param(
            errors, self.name, "vh_band", self.vh_band, 1, allow_none=True
        )
        for param_name in (
            "threshold",
            "max_flood_db",
            "grow_threshold",
            "vh_threshold",
            "vh_grow_threshold",
            "vh_max_flood_db",
        ):
            _validate_real_param(
                errors,
                self.name,
                param_name,
                getattr(self, param_name),
                allow_none=True,
            )
        _validate_real_param(
            errors,
            self.name,
            "double_bounce_db",
            self.double_bounce_db,
            min_value=0.0,
            strict_min=True,
            allow_none=True,
        )
        _validate_real_param(
            errors,
            self.name,
            "nodata",
            self.nodata,
            allow_none=True,
            allow_nan=True,
        )
        _validate_real_param(
            errors, self.name, "max_slope_deg", self.max_slope_deg, min_value=0.0
        )
        _validate_real_param(
            errors,
            self.name,
            "min_bimodality",
            self.min_bimodality,
            min_value=0.0,
            strict_min=True,
        )
        if self.method == "threshold" and self.threshold is None:
            errors.append(
                f"Step '{self.name}': method='threshold' requires threshold to be set."
            )
        _validate_non_empty_suffix(errors, self.name, self.suffix)
        return errors

    def setup(self) -> None:
        """Verify the SAR flood detection helper is importable."""
        from geoai.tools.sar import detect_sar_flood  # noqa: F401

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Run SAR flood detection for a single item."""
        during_path = item[self.input_key]
        output_dir = item.get("output_dir") or os.path.dirname(during_path) or "."
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(during_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}.tif")
        self._check_output_path(output_dir, output_path)
        vector_path = (
            os.path.join(output_dir, f"{base_name}{self.suffix}.gpkg")
            if self.export_vector
            else None
        )
        if vector_path is not None:
            self._check_output_path(output_dir, vector_path)

        from geoai.tools.sar import detect_sar_flood

        result = detect_sar_flood(
            during_flood_path=during_path,
            output_path=output_path,
            pre_flood_path=item.get(self.pre_flood_key),
            band=self.band,
            method=self.method,
            threshold=self.threshold,
            max_flood_db=self.max_flood_db,
            is_db=self.is_db,
            speckle_method=self.speckle_method,
            speckle_window=self.speckle_window,
            enl=self.enl,
            dem_path=item.get(self.dem_key),
            max_slope_deg=self.max_slope_deg,
            exclude_dem_nodata=self.exclude_dem_nodata,
            permanent_water_path=item.get(self.permanent_water_key),
            min_area_pixels=self.min_area_pixels,
            vector_output_path=vector_path,
            nodata=self.nodata,
            verbose=False,
            tile_size=self.tile_size,
            min_bimodality=self.min_bimodality,
            grow_threshold=self.grow_threshold,
            max_hole_pixels=self.max_hole_pixels,
            during_vh_path=item.get(self.during_vh_key),
            pre_vh_path=item.get(self.pre_vh_key),
            vh_band=self.vh_band,
            dual_pol_mode=self.dual_pol_mode,
            vh_threshold=self.vh_threshold,
            vh_grow_threshold=self.vh_grow_threshold,
            vh_max_flood_db=self.vh_max_flood_db,
            double_bounce_db=self.double_bounce_db,
        )
        item[self.output_key] = result["output_path"]
        vec_written = result.get("vector_output_path")
        if vector_path and vec_written:
            item[self.vector_output_key] = vec_written
        item[self.metrics_key] = {
            k: _to_json_safe(result[k]) for k in _SAR_FLOOD_METRIC_KEYS if k in result
        }
        return item


class AccuracyAssessmentStep(PipelineStep):
    """Evaluate predicted raster masks or vector polygons against ground truth.

    Wraps :func:`geoai.utils.metrics.compute_confusion_matrix_report` (raster)
    or :func:`geoai.utils.metrics.evaluate_vector_predictions` (vector) lazily
    and optionally writes a JSON report. Items sharing an ``output_dir``
    should have unique prediction basenames.

    Args:
        name: Step name.
        mode: ``"raster"`` or ``"vector"``.
        band: 1-based band to read in raster mode.
        num_classes: Optional class count (at least 2) in raster mode.
        class_names: Optional class names in raster mode.
        ignore_index: Optional class value to exclude in raster mode.
        boundary_tolerance: Boundary metric tolerance in pixels, or ``None``
            to skip boundary metrics.
        iou_threshold: Minimum IoU for a match in vector mode.
        class_col: Optional class column shared by both vector datasets.
        compute_hausdorff: Whether to compute Hausdorff distances in vector
            mode.
        save_json: Whether to write the report to ``output_dir``.
        suffix: Suffix appended to the report filename.
        prediction_key: Item key for the prediction path.
        ground_truth_key: Item key for the ground truth path.
        output_key: Item key for the report dict.
        report_path_key: Item key for the written report path.
    """

    def __init__(
        self,
        name: str = "accuracy_assessment",
        mode: str = "raster",
        band: int = 1,
        num_classes: Optional[int] = None,
        class_names: Optional[List[str]] = None,
        ignore_index: Optional[int] = None,
        boundary_tolerance: Optional[int] = 2,
        iou_threshold: float = 0.5,
        class_col: Optional[str] = None,
        compute_hausdorff: bool = True,
        save_json: bool = True,
        suffix: str = "_accuracy",
        prediction_key: str = "prediction_path",
        ground_truth_key: str = "ground_truth_path",
        output_key: str = "accuracy_report",
        report_path_key: str = "accuracy_report_path",
    ) -> None:
        super().__init__(name)
        self.mode = mode
        self.band = _coerce_int(band)
        self.num_classes = _coerce_int(num_classes)
        self.class_names = class_names
        self.ignore_index = _coerce_int(ignore_index)
        self.boundary_tolerance = _coerce_int(boundary_tolerance)
        self.iou_threshold = iou_threshold
        self.class_col = class_col
        self.compute_hausdorff = compute_hausdorff
        self.save_json = save_json
        self.suffix = suffix
        self.prediction_key = prediction_key
        self.ground_truth_key = ground_truth_key
        self.output_key = output_key
        self.report_path_key = report_path_key

    def validate(self) -> List[str]:
        """Validate evaluation mode, IoU threshold, and report suffix."""
        errors: List[str] = []
        if self.mode not in {"raster", "vector"}:
            errors.append(
                f"Step '{self.name}': mode must be 'raster' or 'vector', "
                f"got {self.mode!r}"
            )
        _validate_int_param(errors, self.name, "band", self.band, 1)
        _validate_int_param(
            errors, self.name, "num_classes", self.num_classes, 2, allow_none=True
        )
        _validate_int_param(
            errors, self.name, "ignore_index", self.ignore_index, allow_none=True
        )
        _validate_int_param(
            errors,
            self.name,
            "boundary_tolerance",
            self.boundary_tolerance,
            0,
            allow_none=True,
        )
        if self.class_names is not None:
            if (
                not isinstance(self.class_names, (list, tuple))
                or len(self.class_names) == 0
                or not all(isinstance(c, str) for c in self.class_names)
            ):
                errors.append(
                    f"Step '{self.name}': class_names must be None or a non-empty "
                    f"sequence of strings, got {self.class_names!r}"
                )
            elif (
                self.num_classes is not None
                and isinstance(self.num_classes, numbers.Integral)
                and not isinstance(self.num_classes, bool)
                and len(self.class_names) != self.num_classes
            ):
                errors.append(
                    f"Step '{self.name}': class_names length ({len(self.class_names)}) "
                    f"must match num_classes ({self.num_classes})."
                )
        if self.mode == "vector":
            _validate_real_param(
                errors,
                self.name,
                "iou_threshold",
                self.iou_threshold,
                min_value=0.0,
                max_value=1.0,
                strict_min=True,
            )
        if self.save_json:
            _validate_non_empty_suffix(errors, self.name, self.suffix)
        return errors

    def setup(self) -> None:
        """Verify the metrics module is importable."""
        from geoai.utils import metrics  # noqa: F401

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Compute raster or vector accuracy metrics for an item."""
        pred_path = item[self.prediction_key]
        gt_path = item[self.ground_truth_key]
        if self.save_json and not isinstance(pred_path, (str, os.PathLike)):
            raise TypeError(
                f"Step '{self.name}': save_json=True requires "
                f"{self.prediction_key!r} to be a file path, "
                f"got {type(pred_path).__name__}."
            )

        if self.mode == "raster":
            from geoai.utils.metrics import compute_confusion_matrix_report

            raw_report = compute_confusion_matrix_report(
                ground_truth=gt_path,
                prediction=pred_path,
                num_classes=self.num_classes,
                class_names=self.class_names,
                ignore_index=self.ignore_index,
                boundary_tolerance=self.boundary_tolerance,
                band=self.band,
            )
        else:
            from geoai.utils.metrics import evaluate_vector_predictions

            raw_report = evaluate_vector_predictions(
                pred_gdf=pred_path,
                gt_gdf=gt_path,
                iou_threshold=self.iou_threshold,
                class_col=self.class_col,
                compute_hausdorff=self.compute_hausdorff,
            )

        report = _to_json_safe(raw_report)
        if self.save_json:
            from geoai.tools._io import (
                create_temp_path,
                pin_destination_path,
                preserve_existing_mode,
                validate_destination_path,
            )

            output_dir = item.get("output_dir") or os.path.dirname(pred_path) or "."
            os.makedirs(output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(pred_path))[0]
            report_path = os.path.join(output_dir, f"{base_name}{self.suffix}.json")
            self._check_output_path(output_dir, report_path)

            for src in (pred_path, gt_path):
                if (
                    isinstance(src, (str, os.PathLike))
                    and os.fspath(src)
                    and _paths_refer_to_same_file(report_path, os.fspath(src))
                ):
                    raise ValueError(
                        f"Accuracy report path '{report_path}' would overwrite an input file."
                    )

            parent, pinned_out = pin_destination_path(report_path)
            validate_destination_path(pinned_out, check_sidecars=False)
            payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
            tmp_path = create_temp_path(parent or ".", ".geoai_acc_", ".tmp")
            try:
                fd = os.open(
                    tmp_path,
                    os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                )
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                    handle.write(payload)
                preserve_existing_mode(tmp_path, pinned_out)
                validate_destination_path(pinned_out, check_sidecars=False)
                os.replace(tmp_path, pinned_out)
            except BaseException:
                if os.path.lexists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                raise
            item[self.report_path_key] = report_path

        item[self.output_key] = report
        return item


_PANSHARPEN_METHODS = ("brovey", "ihs", "pca", "gram_schmidt")
_PANSHARPEN_RESAMPLING = ("nearest", "bilinear", "cubic", "lanczos", "average")
_PANSHARPEN_OUTPUT_DTYPES = frozenset(
    {
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float32",
        "float64",
    }
)
_PANSHARPEN_WEIGHT_PRESET_LENGTHS: Dict[str, Optional[int]] = {
    "uniform": None,
    "landsat8_rgb": 3,
    "landsat9_rgb": 3,
    "landsat8_bgr": 3,
    "landsat9_bgr": 3,
    "landsat8_rgbn": 4,
    "landsat9_rgbn": 4,
    "landsat8_bgrn": 4,
    "landsat9_bgrn": 4,
}


def _coerce_real(value: Any) -> Any:
    """Convert non-bool Real scalars (e.g. NumPy floats/ints) to builtin int/float."""
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value


def _validate_non_empty_key(
    errors: List[str], step_name: str, param_name: str, value: Any
) -> None:
    """Append a validation error if an item key name is empty."""
    if not isinstance(value, str) or not value.strip():
        errors.append(
            f"Step '{step_name}': {param_name} must be a non-empty string, "
            f"got {value!r}"
        )


def _validate_positive_int_seq(
    errors: List[str], step_name: str, param_name: str, value: Any
) -> bool:
    """Validate an optional sequence of 1-based integer band indices."""
    if value is None:
        return True
    if (
        not isinstance(value, (list, tuple))
        or len(value) == 0
        or any(
            isinstance(v, bool) or not isinstance(v, numbers.Integral) or v < 1
            for v in value
        )
    ):
        errors.append(
            f"Step '{step_name}': {param_name} must be None or a non-empty "
            f"sequence of positive integers, got {value!r}"
        )
        return False
    return True


class PansharpenStep(PipelineStep):
    """Fuse a multispectral GeoTIFF with a higher-resolution panchromatic band.

    Wraps :func:`geoai.tools.pansharpen.pansharpen_image` lazily. Items sharing
    an ``output_dir`` should have unique MS input basenames. Note that
    :class:`GlobStep` directory discovery does not pair MS and PAN files, so
    pass explicit item dicts containing both ``input_key`` and ``pan_key``.
    When checkpointing items that share ``input_path`` with different
    ``pan_path`` or ``output_dir``, pass a custom ``item_key_fn`` to
    :class:`Pipeline`.

    Args:
        name: Step name.
        method: Fusion method (``"brovey"``, ``"ihs"``, ``"pca"``, or
            ``"gram_schmidt"``).
        bands: Optional 1-based MS band indices to fuse.
        pan_band: 1-based band index of the panchromatic raster.
        weights: Optional ``"uniform"``, preset key (e.g.
            ``"landsat8_rgbn"``), or non-negative sequence matching ``bands``.
        resampling: Resampling mode (``"nearest"``, ``"bilinear"``,
            ``"cubic"``, ``"lanczos"``, or ``"average"``).
        match_histogram: Gain/offset-match PAN statistics to MS intensity.
        window_size: Tile size in PAN pixels for two-pass processing, or
            ``None`` to process in one pass.
        nodata: Optional fallback NoData value when input metadata is unset.
        output_nodata: Optional NoData value written to the output raster.
        output_dtype: Optional output dtype (e.g. ``"float32"``, ``"uint16"``).
        clip_range: Optional ``[min, max]`` range to clip valid output values.
        suffix: Suffix appended to output filenames.
        input_key: Item key for the multispectral raster path.
        pan_key: Item key for the panchromatic raster path.
        output_key: Item key for the fused output raster path.
    """

    def __init__(
        self,
        name: str = "pansharpen",
        method: str = "gram_schmidt",
        bands: Optional[Sequence[int]] = None,
        pan_band: int = 1,
        weights: Optional[Union[str, Sequence[float]]] = None,
        resampling: str = "cubic",
        match_histogram: bool = True,
        window_size: Optional[int] = 1024,
        nodata: Optional[float] = None,
        output_nodata: Optional[float] = None,
        output_dtype: Optional[str] = None,
        clip_range: Optional[Sequence[float]] = None,
        suffix: str = "_pansharpened",
        input_key: str = "input_path",
        pan_key: str = "pan_path",
        output_key: str = "pansharpened_path",
    ) -> None:
        super().__init__(name)
        self.method = method
        self.bands = (
            [_coerce_int(b) for b in bands]
            if isinstance(bands, (list, tuple))
            else bands
        )
        self.pan_band = _coerce_int(pan_band)
        self.weights = (
            [_coerce_real(w) for w in weights]
            if isinstance(weights, (list, tuple))
            else weights
        )
        self.resampling = resampling
        self.match_histogram = match_histogram
        self.window_size = _coerce_int(window_size)
        self.nodata = _coerce_real(nodata)
        self.output_nodata = _coerce_real(output_nodata)
        self.output_dtype = output_dtype
        self.clip_range = (
            [_coerce_real(v) for v in clip_range]
            if isinstance(clip_range, (list, tuple))
            else clip_range
        )
        self.suffix = suffix
        self.input_key = input_key
        self.pan_key = pan_key
        self.output_key = output_key

    def validate(self) -> List[str]:
        """Validate pansharpening method, resampling, bands, weights, and keys."""
        errors: List[str] = []
        method_key = self.method.lower() if isinstance(self.method, str) else None
        if method_key not in _PANSHARPEN_METHODS:
            errors.append(
                f"Step '{self.name}': method must be one of "
                f"{list(_PANSHARPEN_METHODS)}, got {self.method!r}"
            )
        resamp_key = (
            self.resampling.lower() if isinstance(self.resampling, str) else None
        )
        if resamp_key not in _PANSHARPEN_RESAMPLING:
            errors.append(
                f"Step '{self.name}': resampling must be one of "
                f"{list(_PANSHARPEN_RESAMPLING)}, got {self.resampling!r}"
            )
        bands_ok = _validate_positive_int_seq(errors, self.name, "bands", self.bands)
        if bands_ok and method_key == "ihs" and self.bands is not None:
            if len(self.bands) != 3:
                errors.append(
                    f"Step '{self.name}': IHS pansharpening requires exactly 3 bands, "
                    f"got {len(self.bands)}."
                )
        _validate_int_param(errors, self.name, "pan_band", self.pan_band, 1)
        _validate_int_param(
            errors, self.name, "window_size", self.window_size, 1, allow_none=True
        )
        if self.weights is not None:
            if isinstance(self.weights, str):
                w_key = self.weights.lower()
                if w_key not in _PANSHARPEN_WEIGHT_PRESET_LENGTHS:
                    errors.append(
                        f"Step '{self.name}': weights preset must be one of "
                        f"{sorted(_PANSHARPEN_WEIGHT_PRESET_LENGTHS)}, "
                        f"got {self.weights!r}"
                    )
                else:
                    expected_len = _PANSHARPEN_WEIGHT_PRESET_LENGTHS[w_key]
                    if (
                        expected_len is not None
                        and bands_ok
                        and self.bands is not None
                        and len(self.bands) != expected_len
                    ):
                        errors.append(
                            f"Step '{self.name}': weights preset {self.weights!r} "
                            f"expects {expected_len} bands, got {len(self.bands)}."
                        )
            elif isinstance(self.weights, (list, tuple)) and len(self.weights) > 0:
                bad_weight = any(
                    isinstance(w, bool)
                    or not isinstance(w, numbers.Real)
                    or not math.isfinite(float(w))
                    or float(w) < 0.0
                    for w in self.weights
                )
                if bad_weight:
                    errors.append(
                        f"Step '{self.name}': weights entries must be finite "
                        f"non-negative numbers, got {self.weights!r}"
                    )
                elif sum(float(w) for w in self.weights) <= 0.0:
                    errors.append(
                        f"Step '{self.name}': weights must have a positive sum, "
                        f"got {self.weights!r}"
                    )
                elif (
                    bands_ok
                    and self.bands is not None
                    and len(self.weights) != len(self.bands)
                ):
                    errors.append(
                        f"Step '{self.name}': weights length ({len(self.weights)}) "
                        f"must match bands length ({len(self.bands)})."
                    )
            else:
                errors.append(
                    f"Step '{self.name}': weights must be None, a preset name, or "
                    f"a non-empty sequence of non-negative numbers, got {self.weights!r}"
                )
        _validate_real_param(
            errors,
            self.name,
            "nodata",
            self.nodata,
            allow_none=True,
            allow_nan=True,
        )
        _validate_real_param(
            errors,
            self.name,
            "output_nodata",
            self.output_nodata,
            allow_none=True,
            allow_nan=True,
        )
        if self.output_dtype is not None:
            if not isinstance(self.output_dtype, str) or not self.output_dtype.strip():
                errors.append(
                    f"Step '{self.name}': output_dtype must be None or one of "
                    f"{sorted(_PANSHARPEN_OUTPUT_DTYPES)}, got {self.output_dtype!r}"
                )
            else:
                try:
                    import numpy as np

                    resolved_dtype = np.dtype(self.output_dtype).name
                except ImportError:
                    resolved_dtype = self.output_dtype
                except (TypeError, ValueError):
                    resolved_dtype = None
                if resolved_dtype not in _PANSHARPEN_OUTPUT_DTYPES:
                    errors.append(
                        f"Step '{self.name}': output_dtype must be None or one of "
                        f"{sorted(_PANSHARPEN_OUTPUT_DTYPES)}, got {self.output_dtype!r}"
                    )
        if self.clip_range is not None:
            if (
                not isinstance(self.clip_range, (list, tuple))
                or len(self.clip_range) != 2
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, numbers.Real)
                    or not math.isfinite(float(v))
                    for v in self.clip_range
                )
                or float(self.clip_range[0]) > float(self.clip_range[1])
            ):
                errors.append(
                    f"Step '{self.name}': clip_range must be None or a [min, max] "
                    f"pair of finite numbers with min <= max, got {self.clip_range!r}"
                )
        _validate_non_empty_suffix(errors, self.name, self.suffix)
        for param_name, val in (
            ("input_key", self.input_key),
            ("pan_key", self.pan_key),
            ("output_key", self.output_key),
        ):
            _validate_non_empty_key(errors, self.name, param_name, val)
        return errors

    def setup(self) -> None:
        """Verify the pansharpening helper is importable."""
        from geoai.tools.pansharpen import pansharpen_image  # noqa: F401

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Write a pansharpened GeoTIFF for a single item."""
        from geoai.tools.pansharpen import pansharpen_image

        ms_path = item[self.input_key]
        pan_path = item[self.pan_key]
        output_dir = item.get("output_dir") or os.path.dirname(ms_path) or "."
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(ms_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}.tif")
        self._check_output_path(output_dir, output_path)

        protected_paths = [output_path] + _companion_output_paths(output_path)
        for src in (ms_path, pan_path):
            if any(
                _paths_refer_to_same_file(p, os.fspath(src)) for p in protected_paths
            ):
                raise ValueError(
                    f"Pansharpen output '{output_path}' would overwrite an input raster."
                )

        clip_tuple = (
            (float(self.clip_range[0]), float(self.clip_range[1]))
            if self.clip_range is not None
            else None
        )
        result_path = pansharpen_image(
            ms=ms_path,
            pan=pan_path,
            output_path=output_path,
            method=self.method,
            bands=self.bands,
            pan_band=self.pan_band,
            weights=self.weights,
            resampling=self.resampling,
            match_histogram=self.match_histogram,
            window_size=self.window_size,
            nodata=self.nodata,
            output_nodata=self.output_nodata,
            output_dtype=self.output_dtype,
            clip_range=clip_tuple,
        )
        item[self.output_key] = str(result_path)
        return item


class PansharpenEvaluateStep(PipelineStep):
    """Evaluate spectral and spatial fidelity of a pansharpened image.

    Wraps :func:`geoai.tools.pansharpen.evaluate_pansharpening` lazily and
    optionally writes a JSON report. Items sharing an ``output_dir`` should
    have unique fused basenames. Note that :class:`GlobStep` directory discovery
    does not pair fused and reference files. For Wald's protocol, ``fused_key``
    must be a fused image produced from **degraded** MS and PAN inputs compared
    against the original untouched MS image, so the full-resolution output of
    :class:`PansharpenStep` cannot be passed straight to this step. When
    checkpointing items that share ``input_path`` with different ``fused`` or
    ``reference`` paths, pass a custom ``item_key_fn`` to :class:`Pipeline`.

    Args:
        name: Step name.
        resolution_ratio: Ratio of MS pixel size to PAN pixel size (for ERGAS).
        data_range: Optional dynamic range for PSNR and SSIM.
        bands: Optional 1-based band indices to compare (file inputs only).
        compute_ssim: Whether to compute per-band and mean SSIM.
        save_json: Whether to write the metrics report as JSON.
        suffix: Suffix appended to the JSON report filename.
        fused_key: Item key for the pansharpened image path or array.
        reference_key: Item key for the reference image path or array.
        output_key: Item key for the JSON-safe metrics dict.
        report_path_key: Item key for the written JSON report path.
    """

    def __init__(
        self,
        name: str = "pansharpen_evaluate",
        resolution_ratio: float = 4.0,
        data_range: Optional[float] = None,
        bands: Optional[Sequence[int]] = None,
        compute_ssim: bool = True,
        save_json: bool = True,
        suffix: str = "_pansharpen_eval",
        fused_key: str = "pansharpened_path",
        reference_key: str = "reference_path",
        output_key: str = "pansharpen_metrics",
        report_path_key: str = "pansharpen_report_path",
    ) -> None:
        super().__init__(name)
        self.resolution_ratio = _coerce_real(resolution_ratio)
        self.data_range = _coerce_real(data_range)
        self.bands = (
            [_coerce_int(b) for b in bands]
            if isinstance(bands, (list, tuple))
            else bands
        )
        self.compute_ssim = compute_ssim
        self.save_json = save_json
        self.suffix = suffix
        self.fused_key = fused_key
        self.reference_key = reference_key
        self.output_key = output_key
        self.report_path_key = report_path_key

    def validate(self) -> List[str]:
        """Validate resolution ratio, data range, bands, suffix, and keys."""
        errors: List[str] = []
        _validate_real_param(
            errors,
            self.name,
            "resolution_ratio",
            self.resolution_ratio,
            min_value=0.0,
            strict_min=True,
        )
        _validate_real_param(
            errors,
            self.name,
            "data_range",
            self.data_range,
            min_value=0.0,
            strict_min=True,
            allow_none=True,
        )
        _validate_positive_int_seq(errors, self.name, "bands", self.bands)
        if self.save_json:
            _validate_non_empty_suffix(errors, self.name, self.suffix)
        for param_name, val in (
            ("fused_key", self.fused_key),
            ("reference_key", self.reference_key),
            ("output_key", self.output_key),
            ("report_path_key", self.report_path_key),
        ):
            _validate_non_empty_key(errors, self.name, param_name, val)
        return errors

    def setup(self) -> None:
        """Verify the pansharpening evaluation helper is importable."""
        from geoai.tools.pansharpen import evaluate_pansharpening  # noqa: F401

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Compute spectral/spatial fidelity metrics for a single item."""
        from geoai.tools.pansharpen import evaluate_pansharpening

        fused = item[self.fused_key]
        reference = item[self.reference_key]
        if self.save_json and not isinstance(fused, (str, os.PathLike)):
            raise TypeError(
                f"Step '{self.name}': save_json=True requires "
                f"{self.fused_key!r} to be a file path, "
                f"got {type(fused).__name__}."
            )

        raw_report = evaluate_pansharpening(
            fused=fused,
            reference=reference,
            resolution_ratio=self.resolution_ratio,
            data_range=self.data_range,
            bands=self.bands,
            compute_ssim=self.compute_ssim,
        )
        report = _to_json_safe(raw_report)
        if self.save_json:
            from geoai.tools._io import (
                create_temp_path,
                pin_destination_path,
                preserve_existing_mode,
                validate_destination_path,
            )

            fused_str = os.fspath(fused)
            output_dir = item.get("output_dir") or os.path.dirname(fused_str) or "."
            os.makedirs(output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(fused_str))[0]
            report_path = os.path.join(output_dir, f"{base_name}{self.suffix}.json")
            self._check_output_path(output_dir, report_path)

            for src in (fused, reference):
                if (
                    isinstance(src, (str, os.PathLike))
                    and os.fspath(src)
                    and _paths_refer_to_same_file(report_path, os.fspath(src))
                ):
                    raise ValueError(
                        f"Pansharpen evaluation report '{report_path}' would "
                        "overwrite an input file."
                    )

            parent, pinned_out = pin_destination_path(report_path)
            validate_destination_path(pinned_out, check_sidecars=False)
            payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
            tmp_path = create_temp_path(parent or ".", ".geoai_ps_eval_", ".tmp")
            try:
                fd = os.open(
                    tmp_path,
                    os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                )
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                    handle.write(payload)
                preserve_existing_mode(tmp_path, pinned_out)
                validate_destination_path(pinned_out, check_sidecars=False)
                os.replace(tmp_path, pinned_out)
            except BaseException:
                if os.path.lexists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                raise
            item[self.report_path_key] = report_path

        item[self.output_key] = report
        return item


class RegularizeVectorStep(PipelineStep):
    """Regularize building or polygon footprints in a vector file.

    Wraps :func:`geoai.utils.geometry.regularize` lazily.

    Args:
        name: Step name.
        parallel_threshold: Distance threshold for merging nearly parallel edges.
        target_crs: Optional projected CRS for regularization.
        simplify: Whether to simplify geometries before regularization.
        simplify_tolerance: Simplification tolerance in CRS units.
        allow_45_degree: Allow 45-degree edges in regularized polygons.
        diagonal_threshold_reduction: Reduction factor in degrees for diagonals.
        allow_circles: Replace near-circular polygons with circles.
        circle_threshold: IoU threshold for circle detection.
        num_cores: Number of CPU cores for regularization.
        include_metadata: Include regularization metadata columns.
        suffix: Suffix appended to the output filename.
        output_format: Optional output extension (e.g. ``".geojson"``,
            ``".gpkg"``, ``".parquet"``). Preserves input extension if ``None``.
        input_key: Item key for the input vector file path.
        output_key: Item key for the regularized output vector file path.
    """

    def __init__(
        self,
        name: str = "regularize_vector",
        parallel_threshold: float = 1.0,
        target_crs: Optional[str] = None,
        simplify: bool = True,
        simplify_tolerance: float = 0.5,
        allow_45_degree: bool = True,
        diagonal_threshold_reduction: float = 15.0,
        allow_circles: bool = True,
        circle_threshold: float = 0.9,
        num_cores: int = 1,
        include_metadata: bool = False,
        suffix: str = "_regularized",
        output_format: Optional[str] = None,
        input_key: str = "vector_path",
        output_key: str = "regularized_path",
    ) -> None:
        super().__init__(name)
        self.parallel_threshold = parallel_threshold
        self.target_crs = target_crs
        self.simplify = simplify
        self.simplify_tolerance = simplify_tolerance
        self.allow_45_degree = allow_45_degree
        self.diagonal_threshold_reduction = diagonal_threshold_reduction
        self.allow_circles = allow_circles
        self.circle_threshold = circle_threshold
        self.num_cores = num_cores
        self.include_metadata = include_metadata
        self.suffix = suffix
        self.output_format = output_format
        self.input_key = input_key
        self.output_key = output_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Regularize vector polygons for a single work item."""
        vector_path = item[self.input_key]
        base_name, in_ext = os.path.splitext(os.path.basename(vector_path))
        ext = self.output_format or in_ext or ".geojson"
        output_dir = item.get("output_dir", os.path.dirname(vector_path) or ".")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}{ext}")
        self._check_output_path(output_dir, output_path)

        from geoai.utils.geometry import regularize
        from geoai.utils.vector import write_vector

        gdf = regularize(
            data=vector_path,
            parallel_threshold=self.parallel_threshold,
            target_crs=self.target_crs,
            simplify=self.simplify,
            simplify_tolerance=self.simplify_tolerance,
            allow_45_degree=self.allow_45_degree,
            diagonal_threshold_reduction=self.diagonal_threshold_reduction,
            allow_circles=self.allow_circles,
            circle_threshold=self.circle_threshold,
            num_cores=self.num_cores,
            include_metadata=self.include_metadata,
            output_path=None,
        )
        write_vector(gdf, output_path)
        item[self.output_key] = output_path
        return item


class SmoothVectorStep(PipelineStep):
    """Smooth jagged polygon edges in a vector file.

    Wraps :func:`geoai.utils.vector.smooth_vector` lazily.

    Args:
        name: Step name.
        segment_length: Optional raster resolution in map units.
        smooth_iterations: Number of smoothing iterations.
        num_cores: Number of CPU cores (0 uses all available cores).
        merge_collection: Dissolve adjacent geometries before smoothing.
        merge_field: Optional attribute column for grouped dissolving.
        merge_multipolygons: Merge adjacent polygons inside MultiPolygons.
        preserve_area: Restore original polygon area after smoothing.
        area_tolerance: Allowed relative area error percentage.
        suffix: Suffix appended to the output filename.
        output_format: Optional output extension (e.g. ``".geojson"``,
            ``".gpkg"``, ``".parquet"``). Preserves input extension if ``None``.
        input_key: Item key for the input vector file path.
        output_key: Item key for the smoothed output vector file path.
    """

    def __init__(
        self,
        name: str = "smooth_vector",
        segment_length: Optional[float] = None,
        smooth_iterations: int = 3,
        num_cores: int = 0,
        merge_collection: bool = True,
        merge_field: Optional[str] = None,
        merge_multipolygons: bool = True,
        preserve_area: bool = True,
        area_tolerance: float = 0.01,
        suffix: str = "_smoothed",
        output_format: Optional[str] = None,
        input_key: str = "vector_path",
        output_key: str = "smoothed_path",
    ) -> None:
        super().__init__(name)
        self.segment_length = segment_length
        self.smooth_iterations = smooth_iterations
        self.num_cores = num_cores
        self.merge_collection = merge_collection
        self.merge_field = merge_field
        self.merge_multipolygons = merge_multipolygons
        self.preserve_area = preserve_area
        self.area_tolerance = area_tolerance
        self.suffix = suffix
        self.output_format = output_format
        self.input_key = input_key
        self.output_key = output_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Smooth vector geometries for a single work item."""
        vector_path = item[self.input_key]
        base_name, in_ext = os.path.splitext(os.path.basename(vector_path))
        ext = self.output_format or in_ext or ".geojson"
        output_dir = item.get("output_dir", os.path.dirname(vector_path) or ".")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{base_name}{self.suffix}{ext}")
        self._check_output_path(output_dir, output_path)

        from geoai.utils.vector import smooth_vector, write_vector

        smoothed = smooth_vector(
            vector_data=vector_path,
            output_path=None,
            segment_length=self.segment_length,
            smooth_iterations=self.smooth_iterations,
            num_cores=self.num_cores,
            merge_collection=self.merge_collection,
            merge_field=self.merge_field,
            merge_multipolygons=self.merge_multipolygons,
            preserve_area=self.preserve_area,
            area_tolerance=self.area_tolerance,
        )
        write_vector(smoothed, output_path)
        item[self.output_key] = output_path
        return item


class MosaicStep(PipelineStep):
    """Mosaic multiple GeoTIFF rasters into a single Cloud Optimized GeoTIFF.

    Accepts either a directory path (delegating to
    :func:`geoai.utils.raster.mosaic_geotiffs` when GDAL is available, with a
    pure-rasterio merge fallback) or a list of GeoTIFF paths (merged with
    ``rasterio.merge.merge`` and written via :func:`geoai.utils.raster.write_cog`).

    Args:
        name: Step name.
        output_filename: Output mosaic filename inside ``output_dir``.
        mask_file: Optional mask GeoTIFF path for clipping directory mosaics.
        nodata: Optional nodata override for the merged mosaic.
        compress: Compression codec passed to ``write_cog``.
        cog: Whether to write the output as a Cloud Optimized GeoTIFF.
        input_key: Item key holding either a directory path or list of raster paths.
        output_key: Item key storing the resulting mosaic path.
    """

    def __init__(
        self,
        name: str = "mosaic",
        output_filename: str = "mosaic.tif",
        mask_file: Optional[str] = None,
        nodata: Optional[float] = None,
        compress: str = "DEFLATE",
        cog: bool = True,
        input_key: str = "input_paths",
        output_key: str = "mosaic_path",
    ) -> None:
        super().__init__(name)
        self.output_filename = output_filename
        self.mask_file = mask_file
        self.nodata = nodata
        self.compress = compress
        self.cog = cog
        self.input_key = input_key
        self.output_key = output_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Mosaic input rasters into a single GeoTIFF or COG."""
        import rasterio
        from rasterio.merge import merge as rio_merge

        source = item[self.input_key]
        out_name = item.get("mosaic_filename", self.output_filename)

        if isinstance(source, (str, os.PathLike)) and os.path.isdir(source):
            output_dir = item.get("output_dir", str(source))
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, out_name)
            self._check_output_path(output_dir, output_path)
            raster_paths = sorted(glob_module.glob(os.path.join(str(source), "*.tif")))
            self._check_input_paths(raster_paths)
            try:
                from geoai.utils.raster import mosaic_geotiffs

                ok = mosaic_geotiffs(str(source), output_path, mask_file=self.mask_file)
                if ok:
                    item[self.output_key] = output_path
                    return item
            except ImportError:
                pass
        else:
            raster_paths = list(source)
            self._check_input_paths(raster_paths)
            default_dir = os.path.dirname(raster_paths[0]) if raster_paths else "."
            output_dir = item.get("output_dir", default_dir or ".")
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, out_name)
            self._check_output_path(output_dir, output_path)

        if not raster_paths:
            raise ValueError(f"Step '{self.name}': no input rasters to mosaic.")

        datasets = [rasterio.open(p) for p in raster_paths]
        try:
            mosaic_arr, mosaic_transform = rio_merge(datasets, nodata=self.nodata)
            ref_crs = datasets[0].crs
            ref_nodata = self.nodata if self.nodata is not None else datasets[0].nodata
        finally:
            for ds in datasets:
                ds.close()

        if self.cog:
            from geoai.utils.raster import write_cog

            write_cog(
                mosaic_arr,
                output_path,
                transform=mosaic_transform,
                crs=ref_crs,
                nodata=ref_nodata,
                compress=self.compress,
            )
        else:
            profile = {
                "driver": "GTiff",
                "height": mosaic_arr.shape[1],
                "width": mosaic_arr.shape[2],
                "count": mosaic_arr.shape[0],
                "dtype": str(mosaic_arr.dtype),
                "crs": ref_crs,
                "transform": mosaic_transform,
                "compress": self.compress,
                "tiled": True,
            }
            if ref_nodata is not None:
                profile["nodata"] = ref_nodata
            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(mosaic_arr)

        item[self.output_key] = output_path
        return item


# ---------------------------------------------------------------------------
# Checkpoint manager
# ---------------------------------------------------------------------------


def _sanitize_item_state(item: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep only JSON-serializable key/value pairs from an item dict."""
    if not item:
        return {}
    safe: Dict[str, Any] = {}
    for k, v in item.items():
        try:
            json.dumps(v)
            safe[k] = v
        except (TypeError, ValueError):
            continue
    return safe


@dataclass
class CheckpointEntry:
    """A single item's status in the checkpoint.

    Attributes:
        item_key: Unique identifier for the item (typically input_path).
        status: Current processing status.
        error: Error message if failed.
        completed_steps: List of step names completed for this item.
        timestamp: ISO-format timestamp of last status change.
        item_state: JSON-serializable intermediate item state persisted after
            each completed step so resumed items can continue from the next step.
    """

    item_key: str
    status: ItemStatus
    error: Optional[str] = None
    completed_steps: List[str] = field(default_factory=list)
    timestamp: str = ""
    item_state: Dict[str, Any] = field(default_factory=dict)


class CheckpointManager:
    """Manages checkpoint state for pipeline resume functionality.

    Stores a JSON file tracking which items and per-item steps have been
    processed, enabling step-level resume-from-checkpoint for long-running
    batch jobs.

    Args:
        checkpoint_path: Path to the checkpoint JSON file.
        config_hash: Hash of the pipeline config for change detection.
    """

    def __init__(self, checkpoint_path: str, config_hash: str = "") -> None:
        """Initialize the checkpoint manager.

        Args:
            checkpoint_path: Path to the checkpoint JSON file.
            config_hash: Hash of pipeline config for staleness detection.
        """
        self.checkpoint_path = checkpoint_path
        self.config_hash = config_hash
        self._entries: Dict[str, CheckpointEntry] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        """Load existing checkpoint file if present."""
        if not os.path.exists(self.checkpoint_path):
            return

        with open(self.checkpoint_path, "r") as f:
            data = json.load(f)

        stored_hash = data.get("config_hash", "")
        if stored_hash and stored_hash != self.config_hash:
            logger.warning(
                "Pipeline config changed since last checkpoint. "
                "Existing progress will be reset."
            )
            self._entries = {}
            return

        for key, entry_data in data.get("entries", {}).items():
            self._entries[key] = CheckpointEntry(
                item_key=key,
                status=ItemStatus(entry_data["status"]),
                error=entry_data.get("error"),
                completed_steps=list(entry_data.get("completed_steps", [])),
                timestamp=entry_data.get("timestamp", ""),
                item_state=dict(entry_data.get("item_state", {})),
            )
        logger.info(
            "Loaded checkpoint with %d entries (%d completed)",
            len(self._entries),
            sum(1 for e in self._entries.values() if e.status == ItemStatus.COMPLETED),
        )

    def save(self) -> None:
        """Persist checkpoint state to disk atomically."""
        with self._lock:
            data: Dict[str, Any] = {
                "config_hash": self.config_hash,
                "last_updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "entries": {},
            }
            for key, entry in self._entries.items():
                entry_dict: Dict[str, Any] = {
                    "status": entry.status.value,
                    "error": entry.error,
                    "completed_steps": list(entry.completed_steps),
                    "timestamp": entry.timestamp,
                }
                if entry.item_state:
                    entry_dict["item_state"] = entry.item_state
                data["entries"][key] = entry_dict
            parent = os.path.dirname(os.path.abspath(self.checkpoint_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".ckpt_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp_path, self.checkpoint_path)
            except BaseException:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                raise

    def get_entry(self, item_key: str) -> Optional[CheckpointEntry]:
        """Return the checkpoint entry for ``item_key``, if present."""
        with self._lock:
            return self._entries.get(item_key)

    def get_completed_steps(self, item_key: str) -> List[str]:
        """Return a copy of completed step names recorded for ``item_key``."""
        with self._lock:
            entry = self._entries.get(item_key)
            return list(entry.completed_steps) if entry is not None else []

    def get_item_state(self, item_key: str) -> Dict[str, Any]:
        """Return a copy of persisted intermediate item state for ``item_key``."""
        with self._lock:
            entry = self._entries.get(item_key)
            return dict(entry.item_state) if entry is not None else {}

    def is_completed(self, item_key: str) -> bool:
        """Check if an item was already completed.

        Args:
            item_key: Unique key for the item.

        Returns:
            ``True`` if the item completed in a previous run.
        """
        with self._lock:
            entry = self._entries.get(item_key)
            return entry is not None and entry.status == ItemStatus.COMPLETED

    def mark_step_completed(
        self,
        item_key: str,
        step_name: str,
        item_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a single step as completed for an in-progress item.

        Args:
            item_key: Unique key for the item.
            step_name: Name of the step that just finished.
            item_state: Optional intermediate item dict to persist.
        """
        with self._lock:
            existing = self._entries.get(item_key)
            steps = list(existing.completed_steps) if existing is not None else []
            if step_name not in steps:
                steps.append(step_name)
            state = (
                _sanitize_item_state(item_state)
                if item_state is not None
                else (dict(existing.item_state) if existing is not None else {})
            )
            self._entries[item_key] = CheckpointEntry(
                item_key=item_key,
                status=ItemStatus.PENDING,
                error=None,
                completed_steps=steps,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                item_state=state,
            )

    def mark_completed(
        self,
        item_key: str,
        steps: List[str],
        item_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Mark an item as completed.

        Args:
            item_key: Unique key for the item.
            steps: List of step names that completed.
            item_state: Optional final item state dict to persist.
        """
        with self._lock:
            self._entries[item_key] = CheckpointEntry(
                item_key=item_key,
                status=ItemStatus.COMPLETED,
                completed_steps=list(steps),
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                item_state=_sanitize_item_state(item_state),
            )

    def mark_failed(
        self,
        item_key: str,
        error: str,
        steps: List[str],
        item_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Mark an item as failed while preserving completed steps and state.

        Args:
            item_key: Unique key for the item.
            error: Error description.
            steps: Steps that completed before failure.
            item_state: Optional intermediate item state dict to persist.
        """
        with self._lock:
            existing = self._entries.get(item_key)
            state = (
                _sanitize_item_state(item_state)
                if item_state is not None
                else (dict(existing.item_state) if existing is not None else {})
            )
            self._entries[item_key] = CheckpointEntry(
                item_key=item_key,
                status=ItemStatus.FAILED,
                error=error,
                completed_steps=list(steps),
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                item_state=state,
            )

    @property
    def stats(self) -> Dict[str, int]:
        """Return counts by status.

        Returns:
            Dict mapping status names to counts.
        """
        with self._lock:
            counts: Dict[str, int] = {s.value: 0 for s in ItemStatus}
            for entry in self._entries.values():
                counts[entry.status.value] += 1
            return counts


# ---------------------------------------------------------------------------
# Step registry for YAML/JSON config deserialization
# ---------------------------------------------------------------------------

_STEP_REGISTRY: Dict[str, type] = {}


def register_step(cls: type) -> type:
    """Register a :class:`PipelineStep` subclass for config deserialization.

    Args:
        cls: A PipelineStep subclass to register.

    Returns:
        The class unchanged (decorator pattern).

    Example:
        >>> @register_step
        ... class MyStep(PipelineStep):
        ...     def process(self, item):
        ...         return item
    """
    _STEP_REGISTRY[cls.__name__] = cls
    return cls


def _step_to_dict(step: PipelineStep) -> Dict[str, Any]:
    """Serialize a step to a dict for config export.

    Args:
        step: PipelineStep instance.

    Returns:
        Dict with ``type``, ``name``, and step-specific parameters.
    """
    d: Dict[str, Any] = {"type": step.__class__.__name__, "name": step.name}
    for key, value in vars(step).items():
        if not key.startswith("_") and key != "name" and not callable(value):
            d[key] = value
    return d


def _step_from_dict(d: Dict[str, Any]) -> PipelineStep:
    """Deserialize a step from a config dict.

    Args:
        d: Dict with ``type`` key and step parameters.

    Returns:
        PipelineStep instance.

    Raises:
        ValueError: If the step type is not registered.
    """
    d = dict(d)  # defensive copy
    step_type = d.pop("type")
    if step_type not in _STEP_REGISTRY:
        raise ValueError(
            f"Unknown step type '{step_type}'. "
            f"Available: {sorted(_STEP_REGISTRY.keys())}"
        )
    cls = _STEP_REGISTRY[step_type]
    return cls(**d)


# Register built-in steps
register_step(GlobStep)
register_step(SemanticSegmentationStep)
register_step(RasterToVectorStep)
register_step(ONNXInferenceStep)
register_step(CanopyHeightStep)
register_step(CleanMaskStep)
register_step(STACDownloadStep)
register_step(CloudMaskStep)
register_step(TemporalCompositeStep)
register_step(TemporalGapFillStep)
register_step(SpeckleFilterStep)
register_step(SARFloodStep)
register_step(AccuracyAssessmentStep)
register_step(PansharpenStep)
register_step(PansharpenEvaluateStep)
register_step(RegularizeVectorStep)
register_step(SmoothVectorStep)
register_step(MosaicStep)


# ---------------------------------------------------------------------------
# Pipeline class
# ---------------------------------------------------------------------------


class Pipeline:
    """Chains PipelineStep operations with parallel execution and checkpointing.

    A Pipeline processes a list of work items through an ordered sequence of
    steps. Items are dicts that accumulate results as they pass through each
    step.

    Args:
        steps: Ordered sequence of PipelineStep instances.
        max_workers: Number of parallel workers. ``1`` for sequential.
        executor_type: Must be ``"thread"``. Thread-based parallelism is
            used because GPU models and lambdas cannot be pickled across
            process boundaries.
        on_error: Error handling policy. ``"skip"`` to continue on failure,
            ``"fail"`` to stop immediately.
        checkpoint_dir: Directory to store checkpoint files. ``None``
            disables checkpointing.
        item_key_fn: Function that extracts a unique key from an item dict.
            Defaults to the ``"input_path"`` value, or a key built from
            the raster stack or the whole item when it is absent.
        name: Optional name for this pipeline (used in checkpoint filename).
        quiet: If ``True``, suppress progress bars.

    Example:
        >>> pipe = Pipeline(
        ...     steps=[step1, step2, step3],
        ...     max_workers=4,
        ...     checkpoint_dir="./checkpoints",
        ... )
        >>> result = pipe.run(items=[{"input_path": "a.tif"}, ...])
        >>> print(result.summary)
    """

    def __init__(
        self,
        steps: Sequence[PipelineStep],
        max_workers: int = 1,
        executor_type: str = "thread",
        on_error: str = "skip",
        checkpoint_dir: Optional[str] = None,
        item_key_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
        name: Optional[str] = None,
        quiet: bool = False,
    ) -> None:
        """Initialize the pipeline.

        Args:
            steps: Ordered sequence of PipelineStep instances.
            max_workers: Number of parallel workers.
            executor_type: Must be ``"thread"``.
            on_error: ``"skip"`` or ``"fail"``.
            checkpoint_dir: Directory for checkpoint files.
            item_key_fn: Function to extract a unique key from an item.
            name: Pipeline name.
            quiet: Suppress progress bars.
        """
        if executor_type != "thread":
            raise ValueError(
                f"Unsupported executor_type '{executor_type}'. "
                "Only 'thread' is supported (GPU models and lambdas "
                "cannot be pickled across process boundaries)."
            )
        self.steps = list(steps)
        self.max_workers = max_workers
        self.executor_type = executor_type
        self.on_error = ErrorPolicy(on_error)
        self.checkpoint_dir = checkpoint_dir
        if item_key_fn is not None:
            self.item_key_fn = item_key_fn
        else:
            temporal_steps = [
                s for s in self.steps if isinstance(s, TemporalGapFillStep)
            ]
            self.item_key_fn = (
                _make_temporal_item_key_fn(temporal_steps)
                if temporal_steps
                else _default_item_key
            )
        self.name = name or "pipeline"
        self.quiet = quiet
        self._checkpoint: Optional[CheckpointManager] = None

    def _config_hash(self) -> str:
        """Compute a hash of the pipeline configuration.

        Includes step types and public parameters so that changing step
        config (e.g. model_path, num_classes) invalidates the checkpoint.
        """
        step_configs = []
        for step in self.steps:
            sc: Dict[str, Any] = {
                "type": step.__class__.__name__,
                "name": step.name,
            }
            for key, value in vars(step).items():
                if not key.startswith("_") and key != "name":
                    hash_key = (
                        "device_str"
                        if isinstance(step, SemanticSegmentationStep)
                        and key == "device"
                        else key
                    )
                    try:
                        json.dumps(value)
                        sc[hash_key] = value
                    except (TypeError, ValueError):
                        sc[hash_key] = repr(value)
            step_configs.append(sc)
        config_str = json.dumps(
            {"name": self.name, "steps": step_configs},
            sort_keys=True,
        )
        return hashlib.md5(config_str.encode()).hexdigest()[:12]

    def _init_checkpoint(self, create_dir: bool = True) -> Optional[CheckpointManager]:
        """Initialize checkpoint manager if checkpoint_dir is set."""
        if not self.checkpoint_dir:
            return None
        if (
            not self.name
            or "/" in self.name
            or "\\" in self.name
            or self.name in (".", "..")
            or "\x00" in self.name
            or os.path.basename(self.name) != self.name
        ):
            raise ValueError(
                f"Invalid pipeline name {self.name!r} for checkpoint filename: "
                "must not contain path separators or parent directory references."
            )
        if create_dir:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        checkpoint_dir_abs = os.path.abspath(self.checkpoint_dir)
        checkpoint_path = os.path.abspath(
            os.path.join(checkpoint_dir_abs, f"{self.name}_checkpoint.json")
        )
        if (
            os.path.commonpath([checkpoint_dir_abs, checkpoint_path])
            != checkpoint_dir_abs
        ):
            raise ValueError(
                f"Invalid pipeline name {self.name!r}: checkpoint path escapes checkpoint_dir."
            )
        return CheckpointManager(checkpoint_path, self._config_hash())

    def validate(self) -> Dict[str, Any]:
        """Validate pipeline structure, step configs, key flow, and checkpoint settings.

        Returns:
            dict: Validation report with keys:
                - ``"valid"`` (bool): ``True`` if no errors were found.
                - ``"errors"`` (list): Blocking configuration errors.
                - ``"warnings"`` (list): Non-blocking advisory warnings.
                - ``"steps"`` (list): Names of configured steps in order.
        """
        errors: List[str] = []
        warnings_list: List[str] = []

        if not self.steps:
            errors.append("Pipeline must contain at least one step.")

        if not isinstance(self.max_workers, int) or self.max_workers < 1:
            errors.append(
                f"max_workers must be an integer >= 1, got {self.max_workers!r}."
            )

        proc_steps = self._processing_steps()
        if self.steps and not proc_steps:
            warnings_list.append(
                "Pipeline contains only GlobStep(s) and no processing steps."
            )

        seen_names: set = set()
        seen_non_glob = False
        produced_keys: set = {
            "input_path",
            "input_paths",
            "input_dir",
            "output_dir",
            "aoi",
            "stac_items",
        }

        for step in self.steps:
            if not isinstance(step, PipelineStep):
                errors.append(
                    f"All pipeline steps must inherit from PipelineStep, got {type(step).__name__}."
                )
                continue

            if not step.name or not isinstance(step.name, str):
                errors.append(
                    f"Step {step.__class__.__name__} must have a non-empty string name."
                )
            elif step.name in seen_names:
                errors.append(
                    f"Duplicate step name {step.name!r}; step names must be unique for checkpoint resume."
                )
            else:
                seen_names.add(step.name)

            if isinstance(step, GlobStep):
                if seen_non_glob:
                    warnings_list.append(
                        f"GlobStep '{step.name}' appears after processing steps; place GlobStep first."
                    )
                produced_keys.add("input_path")
                continue

            seen_non_glob = True

            # Delegate step-specific config validation
            step_errors = step.validate()
            if step_errors:
                errors.extend(step_errors)

            # Check key dependency flow for steps declaring input_key / output_key
            in_key = getattr(step, "input_key", None)
            if in_key and in_key not in produced_keys:
                warnings_list.append(
                    f"Step '{step.name}' expects item key '{in_key}', which is not "
                    "produced by any preceding step (ensure input items provide it)."
                )
            out_key = getattr(step, "output_key", None)
            if out_key:
                produced_keys.add(out_key)
            elif isinstance(step, SemanticSegmentationStep):
                produced_keys.add("output_path")
            if isinstance(step, STACDownloadStep):
                produced_keys.update({"input_path", "input_paths", "stac_downloads"})

        # Validate checkpoint_dir if configured
        if self.checkpoint_dir is not None:
            if (
                not self.name
                or "/" in self.name
                or "\\" in self.name
                or self.name in (".", "..")
                or "\x00" in self.name
                or os.path.basename(self.name) != self.name
            ):
                errors.append(
                    f"Invalid pipeline name {self.name!r} for checkpoint filename."
                )
            ckpt_abs = os.path.abspath(self.checkpoint_dir)
            if os.path.exists(ckpt_abs):
                if not os.path.isdir(ckpt_abs):
                    errors.append(
                        f"checkpoint_dir is not a directory: {self.checkpoint_dir}"
                    )
                elif not os.access(ckpt_abs, os.W_OK):
                    errors.append(
                        f"checkpoint_dir is not writable: {self.checkpoint_dir}"
                    )
            else:
                # Find nearest existing ancestor to verify writability
                probe = os.path.dirname(ckpt_abs)
                while probe and not os.path.exists(probe):
                    parent = os.path.dirname(probe)
                    if parent == probe:
                        break
                    probe = parent
                if not probe or not os.access(probe, os.W_OK):
                    errors.append(
                        f"checkpoint_dir parent is not writable: {self.checkpoint_dir}"
                    )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings_list,
            "steps": [s.name for s in self.steps if isinstance(s, PipelineStep)],
        }

    def _processing_steps(self) -> List[PipelineStep]:
        """Return steps that run per-item (excludes GlobStep)."""
        return [s for s in self.steps if not isinstance(s, GlobStep)]

    def _process_single_item(
        self,
        item: Dict[str, Any],
        item_key: Optional[str] = None,
    ) -> StepResult:
        """Run all processing steps on a single item with step-level checkpoint resume.

        Args:
            item: Work item dict.
            item_key: Optional pre-computed item key for checkpoint lookup.

        Returns:
            StepResult with final item state, completed steps, and success/error info.
        """
        start = time.time()
        current_item = dict(item)
        key = item_key
        completed_steps: List[str] = []

        if self._checkpoint is not None:
            if key is None:
                try:
                    key = self.item_key_fn(item)
                except Exception:
                    key = None
            if key is not None:
                completed_steps = self._checkpoint.get_completed_steps(key)
                saved_state = self._checkpoint.get_item_state(key)
                if saved_state:
                    current_item.update(saved_state)

        for step in self._processing_steps():
            if step.name in completed_steps:
                logger.debug(
                    "Skipping already-completed step '%s' for item '%s'",
                    step.name,
                    key or current_item.get("input_path", "?"),
                )
                continue

            try:
                current_item = step.process(current_item)
            except Exception as e:
                logger.error(
                    "Step '%s' failed on item '%s': %s",
                    step.name,
                    current_item.get("input_path", "?"),
                    e,
                )
                return StepResult(
                    item=current_item,
                    success=False,
                    error=f"Step '{step.name}': {e}",
                    duration=time.time() - start,
                    completed_steps=list(completed_steps),
                )

            completed_steps.append(step.name)
            if self._checkpoint is not None and key is not None:
                self._checkpoint.mark_step_completed(key, step.name, current_item)
                self._checkpoint.save()

        return StepResult(
            item=current_item,
            success=True,
            duration=time.time() - start,
            completed_steps=list(completed_steps),
        )

    def run(
        self,
        items: Optional[List[Dict[str, Any]]] = None,
        input_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        dry_run: bool = False,
    ) -> PipelineResult:
        """Execute the pipeline on a list of items.

        Provide either *items* directly or *input_dir* (which will be
        expanded via :class:`GlobStep` if present, or auto-globbed for
        common raster files (``.tif``, ``.tiff``, ``.jp2``, ``.img``)).

        Args:
            items: List of work item dicts.
            input_dir: Directory of input files.
            output_dir: Default output directory injected into each item.
            dry_run: If ``True``, validate the pipeline, resolve items, and
                inspect checkpoint state to report which items and steps would
                execute vs skip without calling ``step.setup()`` or running any
                steps. Defaults to ``False``.

        Returns:
            :class:`PipelineResult` with completed, failed, and skipped
            lists (and ``dry_run=True`` with ``plan`` populated on dry runs).

        Raises:
            ValueError: If neither *items* nor *input_dir* is provided, or if
                ``dry_run=True`` and :meth:`validate` reports errors.
        """
        start_time = time.perf_counter()
        result = PipelineResult(dry_run=dry_run)

        if items is None and input_dir is None:
            raise ValueError("Provide either 'items' or 'input_dir'")

        # Resolve items from input_dir
        if items is None:
            base_item: Dict[str, Any] = {"input_dir": input_dir}
            if output_dir:
                base_item["output_dir"] = output_dir
            glob_steps = [s for s in self.steps if isinstance(s, GlobStep)]
            glob_step = glob_steps[0] if glob_steps else GlobStep()
            items = glob_step.expand(base_item)
        elif output_dir:
            for item in items:
                item.setdefault("output_dir", output_dir)

        if dry_run:
            validation = self.validate()
            if not validation["valid"]:
                raise ValueError(
                    "Pipeline validation failed: " + "; ".join(validation["errors"])
                )
            ckpt = self._init_checkpoint(create_dir=False)
            proc_step_names = self._step_names()
            items_to_run: List[Dict[str, Any]] = []
            for item in items:
                key = self.item_key_fn(item)
                if ckpt and ckpt.is_completed(key):
                    result.skipped.append(item)
                else:
                    done_steps = ckpt.get_completed_steps(key) if ckpt else []
                    steps_to_skip = [s for s in proc_step_names if s in done_steps]
                    steps_to_run = [s for s in proc_step_names if s not in done_steps]
                    items_to_run.append(
                        {
                            "item_key": key,
                            "steps_to_run": steps_to_run,
                            "steps_to_skip": steps_to_skip,
                        }
                    )
            result.plan = {
                "validation": validation,
                "total_items": len(items),
                "planned_items": len(items_to_run),
                "skipped_items": len(result.skipped),
                "items_to_run": items_to_run,
                "total_step_executions": sum(
                    len(entry["steps_to_run"]) for entry in items_to_run
                ),
            }
            if ckpt is not None:
                result.checkpoint_path = ckpt.checkpoint_path
            result.total_duration = time.perf_counter() - start_time
            return result

        if not items:
            logger.warning("No items to process")
            result.total_duration = time.perf_counter() - start_time
            return result

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Initialize checkpoint
        self._checkpoint = self._init_checkpoint()

        # Setup all processing steps inside try/finally so partial setup tears down
        proc_steps = self._processing_steps()
        setup_steps: List[PipelineStep] = []

        try:
            for step in proc_steps:
                step.setup()
                setup_steps.append(step)

            # Filter already-completed items
            pending_items = []
            for item in items:
                key = self.item_key_fn(item)
                if self._checkpoint and self._checkpoint.is_completed(key):
                    result.skipped.append(item)
                else:
                    pending_items.append(item)

            if result.skipped:
                logger.info(
                    "Skipping %d already-completed items",
                    len(result.skipped),
                )

            # Process
            if self.max_workers <= 1:
                self._run_sequential(pending_items, result)
            else:
                self._run_parallel(pending_items, result)

        finally:
            for step in reversed(setup_steps):
                try:
                    step.teardown()
                except Exception as e:
                    logger.warning("Teardown failed for step '%s': %s", step.name, e)
            if self._checkpoint:
                self._checkpoint.save()

        result.total_duration = time.perf_counter() - start_time
        if self._checkpoint:
            result.checkpoint_path = self._checkpoint.checkpoint_path

        logger.info(
            "Pipeline complete: %d completed, %d failed, %d skipped in %.1fs",
            len(result.completed),
            len(result.failed),
            len(result.skipped),
            result.total_duration,
        )
        return result

    def _step_names(self) -> List[str]:
        """Return names of processing steps."""
        return [s.name for s in self._processing_steps()]

    def _run_sequential(
        self,
        items: List[Dict[str, Any]],
        result: PipelineResult,
    ) -> None:
        """Process items sequentially with a progress bar.

        Args:
            items: Items to process.
            result: PipelineResult to populate.
        """
        for item in tqdm(items, desc=self.name, disable=self.quiet):
            key = self.item_key_fn(item)
            step_result = self._process_single_item(item, item_key=key)

            if step_result.success:
                result.completed.append(step_result.item)
                if self._checkpoint:
                    self._checkpoint.mark_completed(
                        key,
                        step_result.completed_steps or self._step_names(),
                        step_result.item,
                    )
            else:
                if self.on_error == ErrorPolicy.FAIL:
                    if self._checkpoint:
                        self._checkpoint.mark_failed(
                            key,
                            step_result.error or "",
                            step_result.completed_steps,
                            step_result.item,
                        )
                        self._checkpoint.save()
                    raise RuntimeError(
                        f"Pipeline failed on item '{key}': {step_result.error}"
                    )
                result.failed.append((step_result.item, step_result.error))
                if self._checkpoint:
                    self._checkpoint.mark_failed(
                        key,
                        step_result.error or "",
                        step_result.completed_steps,
                        step_result.item,
                    )

            # Periodic checkpoint save
            processed = len(result.completed) + len(result.failed)
            if self._checkpoint and processed % 10 == 0:
                self._checkpoint.save()

    def _run_parallel(
        self,
        items: List[Dict[str, Any]],
        result: PipelineResult,
    ) -> None:
        """Process items in parallel with a progress bar.

        Args:
            items: Items to process.
            result: PipelineResult to populate.
        """
        executor = ThreadPoolExecutor(max_workers=self.max_workers)
        try:
            future_to_item = {
                executor.submit(self._process_single_item, item): item for item in items
            }
            with tqdm(total=len(items), desc=self.name, disable=self.quiet) as pbar:
                for future in as_completed(future_to_item):
                    item = future_to_item[future]
                    key = self.item_key_fn(item)
                    try:
                        step_result = future.result()
                    except Exception as e:
                        step_result = StepResult(item=item, success=False, error=str(e))

                    if step_result.success:
                        result.completed.append(step_result.item)
                        if self._checkpoint:
                            self._checkpoint.mark_completed(
                                key,
                                step_result.completed_steps or self._step_names(),
                                step_result.item,
                            )
                    else:
                        if self._checkpoint:
                            self._checkpoint.mark_failed(
                                key,
                                step_result.error or "",
                                step_result.completed_steps,
                                step_result.item,
                            )
                        if self.on_error == ErrorPolicy.FAIL:
                            if self._checkpoint:
                                self._checkpoint.save()
                            for pending in future_to_item:
                                pending.cancel()
                            raise RuntimeError(
                                f"Pipeline failed on '{key}': {step_result.error}"
                            )
                        result.failed.append((step_result.item, step_result.error))

                    pbar.update(1)

                    # Periodic checkpoint save
                    processed = len(result.completed) + len(result.failed)
                    if self._checkpoint and processed % 10 == 0:
                        self._checkpoint.save()
        finally:
            # Cancel any queued items and wait for in-flight workers so
            # Pipeline.run's teardown never races with an active worker thread.
            executor.shutdown(wait=True, cancel_futures=True)

        if self._checkpoint:
            self._checkpoint.save()

    # -------------------------------------------------------------------
    # Serialization
    # -------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize pipeline configuration to a dict.

        Returns:
            Dict representation of this pipeline's configuration, suitable
            for JSON or YAML export.
        """
        return {
            "name": self.name,
            "max_workers": self.max_workers,
            "executor_type": self.executor_type,
            "on_error": self.on_error.value,
            "checkpoint_dir": self.checkpoint_dir,
            "quiet": self.quiet,
            "steps": [_step_to_dict(step) for step in self.steps],
        }

    def to_json(self, path: str) -> None:
        """Save pipeline configuration to a JSON file.

        Args:
            path: Output JSON file path.
        """
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("Saved pipeline config to %s", path)

    def to_yaml(self, path: str) -> None:
        """Save pipeline configuration to a YAML file.

        Args:
            path: Output YAML file path.

        Raises:
            ImportError: If PyYAML is not installed.
        """
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML support. "
                "Install with: pip install pyyaml"
            )
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
        logger.info("Saved pipeline config to %s", path)

    def __repr__(self) -> str:
        return (
            f"Pipeline(name={self.name!r}, steps={len(self.steps)}, "
            f"max_workers={self.max_workers})"
        )


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_pipeline(config_path: str, **overrides: Any) -> Pipeline:
    """Load a Pipeline from a JSON or YAML config file.

    Args:
        config_path: Path to config file (``.json`` or ``.yaml``/``.yml``).
        **overrides: Override config values (e.g. ``max_workers=8``).

    Returns:
        Configured :class:`Pipeline` instance.

    Raises:
        FileNotFoundError: If config file does not exist.
        ValueError: If config format is not recognized.

    Example:
        >>> pipe = load_pipeline("segmentation_pipeline.yaml", max_workers=8)
        >>> result = pipe.run(input_dir="./data")
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    ext = os.path.splitext(config_path)[1].lower()

    if ext == ".json":
        with open(config_path, "r") as f:
            config = json.load(f)
    elif ext in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML config files. "
                "Install with: pip install pyyaml"
            )
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported config format: '{ext}'. Use .json or .yaml/.yml")

    if config is None:
        raise ValueError(f"Pipeline config file is empty: {config_path}")
    if not isinstance(config, dict):
        raise ValueError(
            f"Pipeline config must be a mapping, got {type(config).__name__}"
        )

    # Apply overrides
    config.update(overrides)

    # Deserialize steps
    step_dicts = config.pop("steps", [])
    steps = [_step_from_dict(d) for d in step_dicts]

    return Pipeline(steps=steps, **config)


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------

__all__ = [
    "Pipeline",
    "PipelineStep",
    "FunctionStep",
    "GlobStep",
    "SemanticSegmentationStep",
    "RasterToVectorStep",
    "ONNXInferenceStep",
    "CanopyHeightStep",
    "CleanMaskStep",
    "STACDownloadStep",
    "CloudMaskStep",
    "TemporalCompositeStep",
    "TemporalGapFillStep",
    "SpeckleFilterStep",
    "SARFloodStep",
    "AccuracyAssessmentStep",
    "PansharpenStep",
    "PansharpenEvaluateStep",
    "RegularizeVectorStep",
    "SmoothVectorStep",
    "MosaicStep",
    "PipelineResult",
    "StepResult",
    "ErrorPolicy",
    "ItemStatus",
    "CheckpointManager",
    "CheckpointEntry",
    "load_pipeline",
    "register_step",
]
