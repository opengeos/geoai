"""ONNX Runtime support for geospatial model inference.

This module provides ONNXGeoModel for loading and running inference with
ONNX models on geospatial data (GeoTIFF), and export_to_onnx for converting
existing PyTorch/Hugging Face models to ONNX format.

Supported tasks:
    - Semantic segmentation (e.g., SegFormer, Mask2Former)
    - Image classification (e.g., ViT, ResNet)
    - Object detection (e.g., DETR, YOLOS)
    - Depth estimation (e.g., Depth Anything, DPT)

Requirements:
    - onnx
    - onnxruntime (or onnxruntime-gpu for GPU acceleration)

Install with::

    pip install geoai-py[onnx]

Example:
    >>> from geoai import export_to_onnx, ONNXGeoModel
    >>> # Export a HuggingFace model to ONNX
    >>> export_to_onnx(
    ...     "nvidia/segformer-b0-finetuned-ade-512-512",
    ...     "segformer.onnx",
    ...     task="semantic-segmentation",
    ... )
    >>> # Load and run inference with the ONNX model
    >>> model = ONNXGeoModel("segformer.onnx", task="semantic-segmentation")
    >>> result = model.predict("input.tif", output_path="output.tif")
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import geopandas as gpd

logger = logging.getLogger(__name__)
import numpy as np
import rasterio
from PIL import Image
from rasterio.features import shapes
from rasterio.windows import Window
from shapely.geometry import shape
from .progress import tqdm


def _check_onnx_deps() -> None:
    """Check that onnx and onnxruntime are installed.

    Raises:
        ImportError: If onnx or onnxruntime is not installed.
    """
    try:
        import onnx  # noqa: F401
    except ImportError:
        raise ImportError(
            "The 'onnx' package is required for ONNX support. "
            "Install it with: pip install geoai-py[onnx]"
        )

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        raise ImportError(
            "The 'onnxruntime' package is required for ONNX support. "
            "Install it with: pip install geoai-py[onnx]  "
            "(use 'onnxruntime-gpu' for GPU acceleration)"
        )


def _check_torch_deps() -> None:
    """Check that torch and transformers are installed (needed for export).

    Raises:
        ImportError: If torch or transformers is not installed.
    """
    try:
        import torch  # noqa: F401
    except ImportError:
        raise ImportError(
            "PyTorch is required for exporting models to ONNX. "
            "Install it from https://pytorch.org/"
        )

    try:
        import transformers  # noqa: F401
    except ImportError:
        raise ImportError(
            "The 'transformers' package is required for exporting "
            "Hugging Face models to ONNX. "
            "Install it with: pip install transformers"
        )


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def export_to_onnx(
    model_name_or_path: str,
    output_path: str,
    task: Optional[str] = None,
    input_height: int = 512,
    input_width: int = 512,
    input_channels: int = 3,
    opset_version: int = 17,
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
    simplify: bool = True,
    device: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Export a PyTorch / Hugging Face model to ONNX format.

    Args:
        model_name_or_path: Hugging Face model name or local checkpoint path.
        output_path: Path where the ``.onnx`` file will be saved.
        task: Model task.  One of ``"semantic-segmentation"``,
            ``"image-classification"``, ``"object-detection"``, or
            ``"depth-estimation"``.  If *None* the function tries to infer
            the task from the model configuration.
        input_height: Height of the dummy input tensor (pixels).
        input_width: Width of the dummy input tensor (pixels).
        input_channels: Number of input channels (default 3 for RGB).
        opset_version: ONNX opset version (default 17).
        dynamic_axes: Optional mapping of dynamic axes for variable-size
            inputs/outputs.  When *None* a sensible default is used so that
            batch size and spatial dimensions are dynamic.
        simplify: Whether to simplify the exported graph with
            ``onnxsim.simplify`` (requires the ``onnxsim`` package).
        device: Device used for tracing (``"cpu"`` recommended for export).
        **kwargs: Extra keyword arguments forwarded to
            ``AutoModel.from_pretrained``.

    Returns:
        Absolute path to the saved ONNX file.

    Raises:
        ImportError: If required packages are missing.
        ValueError: If the task cannot be determined.

    Example:
        >>> export_to_onnx(
        ...     "nvidia/segformer-b0-finetuned-ade-512-512",
        ...     "segformer.onnx",
        ...     task="semantic-segmentation",
        ... )
        'segformer.onnx'
    """
    _check_torch_deps()
    import onnx  # noqa: F811
    import torch
    from transformers import (
        AutoConfig,
        AutoImageProcessor,
        AutoModelForDepthEstimation,
        AutoModelForImageClassification,
        AutoModelForObjectDetection,
        AutoModelForSemanticSegmentation,
    )

    if device is None:
        device = "cpu"

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    task_model_map = {
        "segmentation": AutoModelForSemanticSegmentation,
        "semantic-segmentation": AutoModelForSemanticSegmentation,
        "classification": AutoModelForImageClassification,
        "image-classification": AutoModelForImageClassification,
        "object-detection": AutoModelForObjectDetection,
        "depth-estimation": AutoModelForDepthEstimation,
    }

    if task and task in task_model_map:
        model_cls = task_model_map[task]
    else:
        # Try to infer from config
        try:
            config = AutoConfig.from_pretrained(model_name_or_path)
            architectures = getattr(config, "architectures", [])
            if any("Segmentation" in a for a in architectures):
                model_cls = AutoModelForSemanticSegmentation
                task = task or "semantic-segmentation"
            elif any("Classification" in a for a in architectures):
                model_cls = AutoModelForImageClassification
                task = task or "image-classification"
            elif any("Detection" in a for a in architectures):
                model_cls = AutoModelForObjectDetection
                task = task or "object-detection"
            elif any("Depth" in a for a in architectures):
                model_cls = AutoModelForDepthEstimation
                task = task or "depth-estimation"
            else:
                raise ValueError(
                    f"Cannot infer task from model config. "
                    f"Found architectures: {architectures}. "
                    f"Please specify task= explicitly."
                )
        except Exception as exc:
            raise ValueError(
                "Cannot determine the model task. " "Please specify task= explicitly."
            ) from exc

    model = model_cls.from_pretrained(model_name_or_path, **kwargs)
    model = model.to(device).eval()

    # Try loading the image processor to get expected input size & normalization stats
    image_mean = None
    image_std = None
    do_normalize = None
    rescale_factor = None
    try:
        processor = AutoImageProcessor.from_pretrained(model_name_or_path)
        if hasattr(processor, "size"):
            size = processor.size
            if isinstance(size, dict):
                input_height = size.get("height", input_height)
                input_width = size.get("width", input_width)
            elif isinstance(size, (list, tuple)) and len(size) == 2:
                input_height, input_width = size
        if hasattr(processor, "image_mean") and processor.image_mean is not None:
            image_mean = [float(v) for v in processor.image_mean]
        if hasattr(processor, "image_std") and processor.image_std is not None:
            image_std = [float(v) for v in processor.image_std]
        if hasattr(processor, "do_normalize"):
            do_normalize = bool(processor.do_normalize)
        if (
            hasattr(processor, "rescale_factor")
            and processor.rescale_factor is not None
        ):
            rescale_factor = float(processor.rescale_factor)
    except (AttributeError, TypeError, ValueError):
        pass  # processor introspection is optional; fall back to defaults

    # ------------------------------------------------------------------
    # Build dummy input & dynamic axes
    # ------------------------------------------------------------------
    dummy_input = torch.randn(
        1, input_channels, input_height, input_width, device=device
    )

    input_names = ["pixel_values"]

    if task in ("segmentation", "semantic-segmentation", "depth-estimation"):
        output_names = ["logits"]
    elif task in ("classification", "image-classification"):
        output_names = ["logits"]
    elif task == "object-detection":
        output_names = ["logits", "pred_boxes"]
    else:
        output_names = ["output"]

    if dynamic_axes is None:
        dynamic_axes = {
            "pixel_values": {0: "batch", 2: "height", 3: "width"},
        }
        for name in output_names:
            if task in ("segmentation", "semantic-segmentation", "depth-estimation"):
                dynamic_axes[name] = {0: "batch", 2: "height", 3: "width"}
            else:
                dynamic_axes[name] = {0: "batch"}

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    torch.onnx.export(
        model,
        ({"pixel_values": dummy_input},),
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
    )

    # Validate
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    # Optional simplification
    if simplify:
        try:
            import onnxsim

            onnx_model_simplified, check = onnxsim.simplify(onnx_model)
            if check:
                onnx.save(onnx_model_simplified, output_path)
        except ImportError:
            pass  # onnxsim is optional
        except (RuntimeError, ValueError):
            pass  # simplification can fail for some models; keep original

    # ------------------------------------------------------------------
    # Save metadata alongside the model
    # ------------------------------------------------------------------
    meta = {
        "model_name": model_name_or_path,
        "task": task,
        "input_height": input_height,
        "input_width": input_width,
        "input_channels": input_channels,
        "opset_version": opset_version,
        "output_names": output_names,
    }
    if image_mean is not None:
        meta["image_mean"] = image_mean
    if image_std is not None:
        meta["image_std"] = image_std
    if do_normalize is not None:
        meta["do_normalize"] = do_normalize
    if rescale_factor is not None:
        meta["rescale_factor"] = rescale_factor

    # Include id2label when available
    config = model.config if hasattr(model, "config") else None
    if config and hasattr(config, "id2label"):
        meta["id2label"] = {str(k): v for k, v in config.id2label.items()}
    if config and hasattr(config, "num_labels"):
        meta["num_labels"] = config.num_labels

    meta_path = output_path + ".json"
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    logger.info("ONNX model exported to %s", output_path)
    logger.info("Metadata saved to %s", meta_path)
    return os.path.abspath(output_path)


# ---------------------------------------------------------------------------
# ONNXGeoModel
# ---------------------------------------------------------------------------


class ONNXGeoModel:
    """ONNX Runtime model for geospatial inference with GeoTIFF support.

    This class mirrors the :class:`~geoai.auto.AutoGeoModel` API but uses
    ONNX Runtime instead of PyTorch for inference, enabling deployment on
    edge devices and environments without GPU drivers.

    Attributes:
        session: The ``onnxruntime.InferenceSession`` instance.
        task (str): The model task (e.g. ``"semantic-segmentation"``).
        tile_size (int): Tile size used for processing large images.
        overlap (int): Overlap between adjacent tiles.
        metadata (dict): Model metadata loaded from the sidecar JSON file.

    Example:
        >>> model = ONNXGeoModel("segformer.onnx", task="semantic-segmentation")
        >>> result = model.predict("input.tif", output_path="output.tif")
    """

    def __init__(
        self,
        model_path: str,
        task: Optional[str] = None,
        providers: Optional[List[str]] = None,
        tile_size: int = 1024,
        overlap: int = 128,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Load an ONNX model for geospatial inference.

        Args:
            model_path: Path to the ``.onnx`` model file.
            task: Model task.  One of ``"semantic-segmentation"``,
                ``"image-classification"``, ``"object-detection"``, or
                ``"depth-estimation"``.  If *None*, the task is read from the
                sidecar ``<model>.onnx.json`` metadata file.
            providers: ONNX Runtime execution providers in priority order.
                Defaults to ``["CUDAExecutionProvider",
                "CPUExecutionProvider"]``.
            tile_size: Tile size for processing large images.
            overlap: Overlap between adjacent tiles (in pixels).
            metadata: Optional pre-loaded metadata dict.  When *None* the
                constructor looks for ``<model_path>.json``.

        Raises:
            FileNotFoundError: If *model_path* does not exist.
            ImportError: If onnxruntime is not installed.
        """
        _check_onnx_deps()
        import onnxruntime as ort

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        self.model_path = os.path.abspath(model_path)
        self.tile_size = tile_size
        self.overlap = overlap

        # Load sidecar metadata
        if metadata is not None:
            self.metadata = metadata
        else:
            meta_path = model_path + ".json"
            if os.path.isfile(meta_path):
                with open(meta_path) as fh:
                    self.metadata = json.load(fh)
            else:
                self.metadata = {}

        # Resolve task
        self.task = task or self.metadata.get("task")

        # Label mapping
        self.id2label: Dict[int, str] = {}
        raw = self.metadata.get("id2label", {})
        if raw:
            self.id2label = {int(k): v for k, v in raw.items()}

        # Create session
        if providers is None:
            providers = ort.get_available_providers()
        self.session = ort.InferenceSession(model_path, providers=providers)

        # Inspect inputs / outputs
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape  # may have str dims
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Determine expected spatial size from metadata or model input shape
        self._model_height = self.metadata.get("input_height")
        self._model_width = self.metadata.get("input_width")
        if self._model_height is None and isinstance(self.input_shape, list):
            if len(self.input_shape) == 4:
                h, w = self.input_shape[2], self.input_shape[3]
                if isinstance(h, int) and isinstance(w, int):
                    self._model_height = h
                    self._model_width = w

        active = self.session.get_providers()
        logger.info("ONNX model loaded from %s", model_path)
        logger.info("Execution providers: %s", active)
        if self.task:
            logger.info("Task: %s", self.task)

    # ------------------------------------------------------------------
    # Image I/O helpers (mirrors AutoGeoImageProcessor)
    # ------------------------------------------------------------------

    @staticmethod
    def load_geotiff(
        source: Union[str, "rasterio.DatasetReader"],
        window: Optional[Window] = None,
        bands: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """Load a GeoTIFF file and return data with metadata.

        Args:
            source: Path to GeoTIFF file or open rasterio DatasetReader.
            window: Optional rasterio Window for reading a subset.
            bands: List of band indices to read (1-indexed).

        Returns:
            Tuple of (image array in CHW format, metadata dict).
        """
        should_close = False
        if isinstance(source, str):
            src = rasterio.open(source)
            should_close = True
        else:
            src = source

        try:
            if bands:
                data = src.read(bands, window=window)
            else:
                data = src.read(window=window)

            profile = src.profile.copy()
            if window:
                profile.update(
                    {
                        "height": window.height,
                        "width": window.width,
                        "transform": src.window_transform(window),
                    }
                )

            metadata = {
                "profile": profile,
                "crs": src.crs,
                "transform": profile["transform"],
                "bounds": (
                    src.bounds
                    if not window
                    else rasterio.windows.bounds(window, src.transform)
                ),
                "width": profile["width"],
                "height": profile["height"],
                "count": data.shape[0],
            }
        finally:
            if should_close:
                src.close()

        return data, metadata

    @staticmethod
    def load_image(
        source: Union[str, np.ndarray, "Image.Image"],
        window: Optional[Window] = None,
        bands: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, Optional[Dict]]:
        """Load an image from various sources.

        Args:
            source: Path to image file, numpy array, or PIL Image.
            window: Optional rasterio Window (only for GeoTIFF).
            bands: List of band indices (only for GeoTIFF, 1-indexed).

        Returns:
            Tuple of (image array in CHW format, metadata dict or None).
        """
        if isinstance(source, str):
            try:
                with rasterio.open(source) as src:
                    if src.crs is not None or source.lower().endswith(
                        (".tif", ".tiff")
                    ):
                        return ONNXGeoModel.load_geotiff(source, window, bands)
            except (rasterio.RasterioIOError, rasterio.errors.RasterioIOError):
                pass  # not a rasterio-compatible file; fall through to PIL

            image = Image.open(source).convert("RGB")
            data = np.array(image).transpose(2, 0, 1)
            return data, None

        elif isinstance(source, np.ndarray):
            if source.ndim == 2:
                source = source[np.newaxis, :, :]
            elif source.ndim == 3 and source.shape[2] in [1, 3, 4]:
                source = source.transpose(2, 0, 1)
            return source, None

        elif isinstance(source, Image.Image):
            data = np.array(source.convert("RGB")).transpose(2, 0, 1)
            return data, None

        else:
            raise TypeError(f"Unsupported source type: {type(source)}")

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _prepare_input(
        self,
        data: np.ndarray,
        target_height: Optional[int] = None,
        target_width: Optional[int] = None,
    ) -> np.ndarray:
        """Prepare a CHW uint‑capable array for the ONNX model.

        The method converts to 3‑channel RGB, normalizes to ``[0, 1]``
        float32, resizes to the model's expected spatial dimensions and
        adds a batch dimension.

        Args:
            data: Image array in CHW format.
            target_height: Target height.  Defaults to model metadata.
            target_width: Target width.  Defaults to model metadata.

        Returns:
            Numpy array of shape ``(1, 3, H, W)`` ready for the ONNX
            session.
        """
        # Lazy import to avoid QGIS opencv conflicts
        import cv2

        # CHW → HWC
        if data.ndim == 3:
            img = data.transpose(1, 2, 0)
        else:
            img = data

        # Ensure 3 channels
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[-1] == 1:
            img = np.repeat(img, 3, axis=-1)
        elif img.shape[-1] > 3:
            img = img[..., :3]

        # Percentile normalization to uint8
        if img.dtype != np.uint8:
            out = np.zeros(img.shape, dtype=np.float32)
            for i in range(img.shape[-1]):
                band = img[..., i].astype(np.float32)
                p2, p98 = np.percentile(band, [2, 98])
                if p98 > p2:
                    out[..., i] = np.clip((band - p2) / (p98 - p2), 0, 1)
                else:
                    out[..., i] = 0
            img = (out * 255).astype(np.uint8)

        # Resize to model expected size if needed
        th = target_height or self._model_height
        tw = target_width or self._model_width
        if th and tw and (img.shape[0] != th or img.shape[1] != tw):
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LINEAR)

        # Normalize to float32 [0, 1] (or processor rescale_factor)
        meta = getattr(self, "metadata", None) or {}
        rescale_factor = meta.get("rescale_factor")
        if rescale_factor is not None:
            img = img.astype(np.float32) * float(rescale_factor)
        else:
            img = img.astype(np.float32) / 255.0

        # Apply ImageNet / processor channel normalization when present in metadata
        do_normalize = meta.get("do_normalize", True)
        image_mean = meta.get("image_mean")
        image_std = meta.get("image_std")
        if do_normalize and image_mean is not None and image_std is not None:
            mean_arr = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, -1)
            std_arr = np.asarray(image_std, dtype=np.float32).reshape(1, 1, -1)
            if (
                mean_arr.shape[-1] == img.shape[-1]
                and std_arr.shape[-1] == img.shape[-1]
            ):
                img = (img - mean_arr) / np.where(std_arr == 0, 1.0, std_arr)

        # HWC -> NCHW
        tensor = img.transpose(2, 0, 1)[np.newaxis, ...]
        return tensor

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        source: Union[str, np.ndarray, "Image.Image"],
        output_path: Optional[str] = None,
        output_vector_path: Optional[str] = None,
        window: Optional[Window] = None,
        bands: Optional[List[int]] = None,
        threshold: float = 0.5,
        box_threshold: float = 0.3,
        min_object_area: int = 100,
        simplify_tolerance: float = 1.0,
        batch_size: int = 1,
        return_probabilities: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Run inference on a GeoTIFF or image.

        This method follows the same interface as
        :meth:`~geoai.auto.AutoGeoModel.predict`.

        Args:
            source: Input image path, numpy array, or PIL Image.
            output_path: Path to save output GeoTIFF (segmentation / depth).
            output_vector_path: Path to save vectorised output.
            window: Optional rasterio Window for reading a subset.
            bands: Band indices to read (1-indexed).
            threshold: Threshold for binary masks (segmentation).
            box_threshold: Confidence threshold for detections.
            min_object_area: Minimum polygon area in pixels for
                vectorization.
            simplify_tolerance: Tolerance for polygon simplification.
            batch_size: Batch size for tiled processing (reserved for
                future use).
            return_probabilities: Whether to return probability maps.
            **kwargs: Extra keyword arguments (currently unused).

        Returns:
            Dictionary with results (``mask``, ``class``, ``boxes`` etc.)
            depending on the task, plus ``metadata``.

        Example:
            >>> model = ONNXGeoModel("segformer.onnx",
            ...                      task="semantic-segmentation")
            >>> result = model.predict("input.tif", output_path="output.tif")
        """
        # Handle URL sources
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            import requests

            with requests.get(source, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                pil_image = Image.open(resp.raw).convert("RGB")
            data = np.array(pil_image).transpose(2, 0, 1)
            metadata = None
        else:
            data, metadata = self.load_image(source, window, bands)

        # Determine spatial size
        if data.ndim == 3:
            _, height, width = data.shape
        else:
            height, width = data.shape

        # Classification never uses tiled processing
        use_tiled = (
            height > self.tile_size or width > self.tile_size
        ) and self.task not in ("classification", "image-classification")

        if use_tiled:
            result = self._predict_tiled(
                data,
                metadata,
                threshold=threshold,
                return_probabilities=return_probabilities,
                box_threshold=box_threshold,
            )
        else:
            result = self._predict_single(
                data,
                metadata,
                threshold=threshold,
                return_probabilities=return_probabilities,
                box_threshold=box_threshold,
            )

        # Save GeoTIFF
        if output_path and metadata:
            out_data = result.get("mask", result.get("output"))
            if out_data is not None:
                self._save_geotiff(out_data, output_path, metadata, nodata=0)
                result["output_path"] = output_path

        # Save vector
        if output_vector_path and metadata and "mask" in result:
            gdf = self.mask_to_vector(
                result["mask"],
                metadata,
                threshold=threshold,
                min_object_area=min_object_area,
                simplify_tolerance=simplify_tolerance,
            )
            if gdf is not None and len(gdf) > 0:
                gdf.to_file(output_vector_path)
                result["vector_path"] = output_vector_path
                result["geodataframe"] = gdf

        return result

    # ------------------------------------------------------------------
    # Internal prediction helpers
    # ------------------------------------------------------------------

    def _predict_single(
        self,
        data: np.ndarray,
        metadata: Optional[Dict],
        threshold: float = 0.5,
        return_probabilities: bool = False,
        box_threshold: float = 0.3,
    ) -> Dict[str, Any]:
        """Run inference on a single (non-tiled) image."""
        original_h = data.shape[1] if data.ndim == 3 else data.shape[0]
        original_w = data.shape[2] if data.ndim == 3 else data.shape[1]

        input_tensor = self._prepare_input(data)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})

        result = self._process_outputs(
            outputs,
            (original_h, original_w),
            threshold,
            return_probabilities,
            box_threshold=box_threshold,
        )
        result["metadata"] = metadata
        return result

    def _predict_tiled(
        self,
        data: np.ndarray,
        metadata: Optional[Dict],
        threshold: float = 0.5,
        return_probabilities: bool = False,
        box_threshold: float = 0.3,
    ) -> Dict[str, Any]:
        """Run tiled inference for large images."""
        # Lazy import to avoid QGIS opencv conflicts
        import cv2

        if not (0 <= 2 * self.overlap < self.tile_size):
            raise ValueError(
                f"Invalid tiling configuration: requires 0 <= 2 * overlap < tile_size, "
                f"got tile_size={self.tile_size}, overlap={self.overlap}"
            )

        if data.ndim == 3:
            _, height, width = data.shape
        else:
            height, width = data.shape

        effective = self.tile_size - 2 * self.overlap
        n_x = max(1, int(np.ceil(width / effective)))
        n_y = max(1, int(np.ceil(height / effective)))
        total = n_x * n_y

        if self.task == "object-detection":
            all_boxes: List[np.ndarray] = []
            all_scores: List[np.ndarray] = []
            all_labels: List[np.ndarray] = []
            with tqdm(total=total, desc="Processing tiles") as pbar:
                for iy in range(n_y):
                    y_start = max(0, iy * effective - self.overlap)
                    y_end = min(height, (iy + 1) * effective + self.overlap)
                    for ix in range(n_x):
                        x_start = max(0, ix * effective - self.overlap)
                        x_end = min(width, (ix + 1) * effective + self.overlap)
                        tile = (
                            data[:, y_start:y_end, x_start:x_end]
                            if data.ndim == 3
                            else data[y_start:y_end, x_start:x_end]
                        )
                        tile_res = self._predict_single(
                            tile,
                            None,
                            threshold=threshold,
                            return_probabilities=False,
                            box_threshold=box_threshold,
                        )
                        t_boxes = tile_res.get("boxes")
                        if t_boxes is not None and len(t_boxes) > 0:
                            offset_boxes = np.asarray(t_boxes, dtype=np.float32).copy()
                            offset_boxes[:, [0, 2]] += x_start
                            offset_boxes[:, [1, 3]] += y_start
                            all_boxes.append(offset_boxes)
                            all_scores.append(
                                np.asarray(tile_res["scores"], dtype=np.float32)
                            )
                            all_labels.append(
                                np.asarray(tile_res["labels"], dtype=np.int64)
                            )
                        pbar.update(1)

            if not all_boxes:
                return {
                    "boxes": np.empty((0, 4), dtype=np.float32),
                    "scores": np.empty((0,), dtype=np.float32),
                    "labels": np.empty((0,), dtype=np.int64),
                    "metadata": metadata,
                }

            cat_boxes = np.concatenate(all_boxes, axis=0)
            cat_scores = np.concatenate(all_scores, axis=0)
            cat_labels = np.concatenate(all_labels, axis=0)
            keep_indices: List[int] = []
            for cls_id in np.unique(cat_labels):
                cls_idx = np.where(cat_labels == cls_id)[0]
                order = cls_idx[np.argsort(cat_scores[cls_idx])[::-1]]
                while order.size > 0:
                    cur = int(order[0])
                    keep_indices.append(cur)
                    if order.size == 1:
                        break
                    rest = order[1:]
                    xx1 = np.maximum(cat_boxes[cur, 0], cat_boxes[rest, 0])
                    yy1 = np.maximum(cat_boxes[cur, 1], cat_boxes[rest, 1])
                    xx2 = np.minimum(cat_boxes[cur, 2], cat_boxes[rest, 2])
                    yy2 = np.minimum(cat_boxes[cur, 3], cat_boxes[rest, 3])
                    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
                    area_cur = max(
                        0.0,
                        (cat_boxes[cur, 2] - cat_boxes[cur, 0])
                        * (cat_boxes[cur, 3] - cat_boxes[cur, 1]),
                    )
                    area_rest = np.maximum(
                        0.0, cat_boxes[rest, 2] - cat_boxes[rest, 0]
                    ) * np.maximum(0.0, cat_boxes[rest, 3] - cat_boxes[rest, 1])
                    union = area_cur + area_rest - inter
                    iou = np.where(union > 0, inter / union, 0.0)
                    order = rest[iou <= 0.5]
            keep_arr = np.array(keep_indices, dtype=np.int64)
            return {
                "boxes": cat_boxes[keep_arr],
                "scores": cat_scores[keep_arr],
                "labels": cat_labels[keep_arr],
                "metadata": metadata,
            }

        is_depth = self.task == "depth-estimation"
        mask_output = np.zeros((height, width), dtype=np.float32)
        prob_output: Optional[np.ndarray] = None
        discrete_votes: Optional[np.ndarray] = None
        final_mask: Optional[np.ndarray] = None
        band_buf: Optional[np.ndarray] = None
        band_is_discrete = False
        band_y0 = 0
        max_band_h = min(height, self.tile_size)
        count_output = np.zeros((height, width), dtype=np.float32)

        logger.info("Processing %d tiles (%dx%d)", total, n_x, n_y)

        with tqdm(total=total, desc="Processing tiles") as pbar:
            for iy in range(n_y):
                row_y_start = max(0, iy * effective - self.overlap)
                row_y_end = min(height, (iy + 1) * effective + self.overlap)
                for ix in range(n_x):
                    x_start = max(0, ix * effective - self.overlap)
                    y_start = row_y_start
                    x_end = min(width, (ix + 1) * effective + self.overlap)
                    y_end = row_y_end

                    if data.ndim == 3:
                        tile = data[:, y_start:y_end, x_start:x_end]
                    else:
                        tile = data[y_start:y_end, x_start:x_end]

                    tile_h = y_end - y_start
                    tile_w = x_end - x_start

                    try:
                        tile_result = self._predict_single(
                            tile,
                            None,
                            threshold=threshold,
                            return_probabilities=True,
                            box_threshold=box_threshold,
                        )
                        if "depth" in tile_result:
                            is_depth = True

                        if is_depth:
                            tile_depth = tile_result.get(
                                "depth", tile_result.get("output")
                            )
                            if tile_depth is not None:
                                while tile_depth.ndim > 2:
                                    tile_depth = tile_depth[0]
                                if tile_depth.shape != (tile_h, tile_w):
                                    tile_depth = cv2.resize(
                                        tile_depth.astype(np.float32),
                                        (tile_w, tile_h),
                                        interpolation=cv2.INTER_LINEAR,
                                    )
                                mask_output[
                                    y_start:y_end, x_start:x_end
                                ] += tile_depth.astype(np.float32)
                                count_output[y_start:y_end, x_start:x_end] += 1
                            pbar.update(1)
                            continue

                        tile_probs = tile_result.get("probabilities")
                        if (
                            tile_probs is not None
                            and isinstance(tile_probs, np.ndarray)
                            and tile_probs.ndim == 3
                            and tile_probs.shape[0] > 1
                        ):
                            num_classes = tile_probs.shape[0]
                            if tile_probs.shape[1:] != (tile_h, tile_w):
                                resized = np.empty(
                                    (num_classes, tile_h, tile_w), dtype=np.float32
                                )
                                for c in range(num_classes):
                                    resized[c] = cv2.resize(
                                        tile_probs[c].astype(np.float32),
                                        (tile_w, tile_h),
                                        interpolation=cv2.INTER_LINEAR,
                                    )
                                tile_probs = resized
                            if return_probabilities:
                                if prob_output is None:
                                    prob_output = np.zeros(
                                        (num_classes, height, width), dtype=np.float32
                                    )
                                prob_output[
                                    :, y_start:y_end, x_start:x_end
                                ] += tile_probs.astype(np.float32)
                            else:
                                if final_mask is None:
                                    final_mask = np.zeros(
                                        (height, width), dtype=np.uint8
                                    )
                                if self.overlap == 0:
                                    final_mask[y_start:y_end, x_start:x_end] = (
                                        np.argmax(tile_probs, axis=0).astype(np.uint8)
                                    )
                                else:
                                    if band_buf is None:
                                        band_buf = np.zeros(
                                            (num_classes, max_band_h, width),
                                            dtype=np.float32,
                                        )
                                    ly0 = y_start - band_y0
                                    ly1 = y_end - band_y0
                                    band_buf[
                                        :, ly0:ly1, x_start:x_end
                                    ] += tile_probs.astype(np.float32)
                            count_output[y_start:y_end, x_start:x_end] += 1
                        else:
                            tile_mask = tile_result.get(
                                "mask", tile_result.get("output")
                            )
                            if (
                                tile_probs is not None
                                and isinstance(tile_probs, np.ndarray)
                                and (
                                    tile_probs.ndim == 2
                                    or (
                                        tile_probs.ndim == 3
                                        and tile_probs.shape[0] == 1
                                    )
                                )
                            ):
                                tile_arr = (
                                    tile_probs[0]
                                    if tile_probs.ndim == 3
                                    else tile_probs
                                ).astype(np.float32)
                                if tile_arr.shape != (tile_h, tile_w):
                                    tile_arr = cv2.resize(
                                        tile_arr,
                                        (tile_w, tile_h),
                                        interpolation=cv2.INTER_LINEAR,
                                    )
                                mask_output[y_start:y_end, x_start:x_end] += tile_arr
                                count_output[y_start:y_end, x_start:x_end] += 1
                            elif tile_mask is not None:
                                while tile_mask.ndim > 2:
                                    tile_mask = tile_mask[0]
                                is_discrete_multi = (
                                    discrete_votes is not None
                                    or band_is_discrete
                                    or (
                                        tile_mask.dtype.kind in ("i", "u")
                                        and tile_mask.size > 0
                                        and int(tile_mask.max()) > 1
                                    )
                                )
                                if is_discrete_multi:
                                    if tile_mask.shape != (tile_h, tile_w):
                                        tile_mask = cv2.resize(
                                            tile_mask.astype(np.float32),
                                            (tile_w, tile_h),
                                            interpolation=cv2.INTER_NEAREST,
                                        ).astype(np.int64)
                                    max_cls = (
                                        int(tile_mask.max()) if tile_mask.size else 0
                                    )
                                    if return_probabilities:
                                        if discrete_votes is None:
                                            num_cls = max(max_cls + 1, 2)
                                            discrete_votes = np.zeros(
                                                (num_cls, height, width),
                                                dtype=np.float32,
                                            )
                                            discrete_votes[0] = (
                                                count_output - mask_output
                                            )
                                            discrete_votes[1] = mask_output
                                        elif max_cls >= discrete_votes.shape[0]:
                                            grown = np.zeros(
                                                (max_cls + 1, height, width),
                                                dtype=np.float32,
                                            )
                                            grown[: discrete_votes.shape[0]] = (
                                                discrete_votes
                                            )
                                            discrete_votes = grown
                                        for cls_id in np.unique(tile_mask):
                                            cls_idx = int(cls_id)
                                            if cls_idx >= 0:
                                                discrete_votes[
                                                    cls_idx,
                                                    y_start:y_end,
                                                    x_start:x_end,
                                                ] += (
                                                    tile_mask == cls_id
                                                )
                                    else:
                                        if final_mask is None:
                                            final_mask = np.zeros(
                                                (height, width), dtype=np.uint8
                                            )
                                        if self.overlap == 0:
                                            if not band_is_discrete:
                                                prior = count_output > 0
                                                final_mask[prior] = (
                                                    mask_output[prior]
                                                    > (
                                                        count_output[prior]
                                                        - mask_output[prior]
                                                    )
                                                ).astype(np.uint8)
                                                band_is_discrete = True
                                            final_mask[y_start:y_end, x_start:x_end] = (
                                                np.clip(tile_mask, 0, 255).astype(
                                                    np.uint8
                                                )
                                            )
                                        else:
                                            if band_buf is None:
                                                num_cls = max(max_cls + 1, 2)
                                                band_buf = np.zeros(
                                                    (num_cls, max_band_h, width),
                                                    dtype=np.float32,
                                                )
                                                band_is_discrete = True
                                                if band_y0 > 0:
                                                    final_mask[:band_y0] = (
                                                        mask_output[:band_y0]
                                                        > (
                                                            count_output[:band_y0]
                                                            - mask_output[:band_y0]
                                                        )
                                                    ).astype(np.uint8)
                                                live_h = row_y_end - band_y0
                                                band_buf[0, :live_h, :] = (
                                                    count_output[band_y0:row_y_end]
                                                    - mask_output[band_y0:row_y_end]
                                                )
                                                band_buf[1, :live_h, :] = mask_output[
                                                    band_y0:row_y_end
                                                ]
                                            elif max_cls >= band_buf.shape[0]:
                                                grown = np.zeros(
                                                    (max_cls + 1, max_band_h, width),
                                                    dtype=np.float32,
                                                )
                                                grown[: band_buf.shape[0]] = band_buf
                                                band_buf = grown
                                            ly0 = y_start - band_y0
                                            ly1 = y_end - band_y0
                                            for cls_id in np.unique(tile_mask):
                                                cls_idx = int(cls_id)
                                                if cls_idx >= 0:
                                                    band_buf[
                                                        cls_idx,
                                                        ly0:ly1,
                                                        x_start:x_end,
                                                    ] += (
                                                        tile_mask == cls_id
                                                    )
                                    count_output[y_start:y_end, x_start:x_end] += 1
                                else:
                                    if tile_mask.shape != (tile_h, tile_w):
                                        tile_mask = cv2.resize(
                                            tile_mask.astype(np.float32),
                                            (tile_w, tile_h),
                                            interpolation=cv2.INTER_LINEAR,
                                        )
                                    mask_output[
                                        y_start:y_end, x_start:x_end
                                    ] += tile_mask
                                    count_output[y_start:y_end, x_start:x_end] += 1
                    except (RuntimeError, ValueError, IndexError) as e:
                        logger.error("Error processing tile (%d, %d): %s", ix, iy, e)

                    pbar.update(1)

                next_y_start = (
                    max(0, (iy + 1) * effective - self.overlap)
                    if iy + 1 < n_y
                    else height
                )
                flush_h = next_y_start - band_y0
                if flush_h > 0:
                    if band_buf is not None and final_mask is not None:
                        final_mask[band_y0:next_y_start, :] = np.argmax(
                            band_buf[:, :flush_h, :], axis=0
                        ).astype(np.uint8)
                        keep_h = max(0, row_y_end - next_y_start)
                        if keep_h > 0:
                            band_buf[:, :keep_h, :] = band_buf[
                                :, flush_h : flush_h + keep_h, :
                            ].copy()
                        band_buf[:, keep_h:, :] = 0.0
                    band_y0 = next_y_start

        count_output = np.maximum(count_output, 1)

        if is_depth:
            depth_output = mask_output / count_output
            return {
                "output": depth_output,
                "depth": depth_output,
                "metadata": metadata,
            }

        if prob_output is not None:
            prob_output /= count_output[np.newaxis, :, :]
            return {
                "mask": np.argmax(prob_output, axis=0).astype(np.uint8),
                "probabilities": prob_output if return_probabilities else None,
                "metadata": metadata,
            }

        if discrete_votes is not None:
            mask = np.argmax(discrete_votes, axis=0).astype(np.uint8)
            if return_probabilities:
                discrete_votes /= count_output[np.newaxis, :, :]
            return {
                "mask": mask,
                "probabilities": discrete_votes if return_probabilities else None,
                "metadata": metadata,
            }

        if final_mask is not None:
            return {
                "mask": final_mask,
                "probabilities": None,
                "metadata": metadata,
            }

        mask_output /= count_output

        return {
            "mask": (mask_output > threshold).astype(np.uint8),
            "probabilities": mask_output if return_probabilities else None,
            "metadata": metadata,
        }

    # ------------------------------------------------------------------
    # Output processing
    # ------------------------------------------------------------------

    def _process_outputs(
        self,
        outputs: List[np.ndarray],
        original_size: Tuple[int, int],
        threshold: float = 0.5,
        return_probabilities: bool = False,
        box_threshold: float = 0.3,
    ) -> Dict[str, Any]:
        """Map raw ONNX outputs to a result dict.

        Args:
            outputs: List of numpy arrays returned by
                ``session.run()``.
            original_size: ``(height, width)`` of the input before
                resizing.
            threshold: Binary threshold for segmentation masks.
            return_probabilities: Whether to include probability maps.
            box_threshold: Confidence threshold for object detection boxes.

        Returns:
            Result dictionary.
        """
        # Lazy import to avoid QGIS opencv conflicts
        import cv2

        result: Dict[str, Any] = {}
        oh, ow = original_size

        if self.task in ("segmentation", "semantic-segmentation"):
            logits = outputs[0]  # (1, C, H, W)
            if logits.ndim == 4:
                if logits.shape[1] == 1:
                    probs = 1.0 / (1.0 + np.exp(-logits))
                    prob_2d = probs[0, 0]
                    if prob_2d.shape != (oh, ow):
                        prob_2d = cv2.resize(
                            prob_2d.astype(np.float32),
                            (ow, oh),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    result["mask"] = (prob_2d > threshold).astype(np.uint8)
                    if return_probabilities:
                        result["probabilities"] = prob_2d
                else:
                    # Softmax -> resize class probabilities -> argmax
                    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
                    probs = exp / exp.sum(axis=1, keepdims=True)
                    probs_chw = probs[0]  # (C, H, W)

                    if probs_chw.shape[1:] != (oh, ow):
                        num_classes = probs_chw.shape[0]
                        resized = np.empty((num_classes, oh, ow), dtype=np.float32)
                        for c in range(num_classes):
                            resized[c] = cv2.resize(
                                probs_chw[c].astype(np.float32),
                                (ow, oh),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        probs_chw = resized

                    result["mask"] = probs_chw.argmax(axis=0).astype(np.uint8)
                    if return_probabilities:
                        result["probabilities"] = probs_chw

        elif self.task in ("classification", "image-classification"):
            logits = outputs[0]  # (1, C)
            exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = exp / exp.sum(axis=-1, keepdims=True)
            pred = int(probs.argmax(axis=-1).squeeze())
            result["class"] = pred
            result["probabilities"] = probs.squeeze()
            if self.id2label:
                result["label"] = self.id2label.get(pred, str(pred))

        elif self.task == "object-detection":
            logits = outputs[0]  # (1, N, num_classes) or (1, N, num_classes + 1)
            pred_boxes = outputs[1] if len(outputs) > 1 else None  # (1, N, 4)
            if pred_boxes is not None:
                logits_2d = np.squeeze(logits, axis=0)
                if logits_2d.ndim == 1:
                    logits_2d = logits_2d[np.newaxis, :]
                meta = getattr(self, "metadata", None) or {}
                num_labels = meta.get("num_labels")
                if (
                    num_labels is not None
                    and logits_2d.shape[-1] == int(num_labels) + 1
                ):
                    # DETR/YOLOS models output a trailing no-object background class
                    shifted = logits_2d - logits_2d.max(axis=-1, keepdims=True)
                    exp_l = np.exp(shifted)
                    class_probs = (exp_l / np.sum(exp_l, axis=-1, keepdims=True))[
                        ..., :-1
                    ]
                else:
                    # Sigmoid-style detectors (RT-DETR, Deformable-DETR, generic)
                    class_probs = 1.0 / (1.0 + np.exp(-np.clip(logits_2d, -88.0, 88.0)))

                scores = class_probs.max(axis=-1)
                labels = class_probs.argmax(axis=-1)
                boxes = np.squeeze(pred_boxes, axis=0)
                if boxes.ndim == 1:
                    boxes = boxes[np.newaxis, :]

                # Convert normalized (cx, cy, w, h) to pixel (x1, y1, x2, y2)
                if boxes.size > 0 and float(np.max(np.abs(boxes))) <= 1.5:
                    cx, cy, bw, bh = (
                        boxes[:, 0] * ow,
                        boxes[:, 1] * oh,
                        boxes[:, 2] * ow,
                        boxes[:, 3] * oh,
                    )
                    boxes = np.stack(
                        [
                            np.clip(cx - 0.5 * bw, 0.0, float(ow)),
                            np.clip(cy - 0.5 * bh, 0.0, float(oh)),
                            np.clip(cx + 0.5 * bw, 0.0, float(ow)),
                            np.clip(cy + 0.5 * bh, 0.0, float(oh)),
                        ],
                        axis=-1,
                    )

                keep = scores > box_threshold
                result["boxes"] = boxes[keep]
                result["scores"] = scores[keep]
                result["labels"] = labels[keep]

        elif self.task == "depth-estimation":
            depth = outputs[0].squeeze()
            if depth.shape != (oh, ow):
                depth = cv2.resize(
                    depth.astype(np.float32),
                    (ow, oh),
                    interpolation=cv2.INTER_LINEAR,
                )
            result["output"] = depth
            result["depth"] = depth

        else:
            # Fallback – expose raw outputs
            result["output"] = outputs[0]

        return result

    # ------------------------------------------------------------------
    # Vectorization
    # ------------------------------------------------------------------

    @staticmethod
    def mask_to_vector(
        mask: np.ndarray,
        metadata: Dict,
        threshold: float = 0.5,
        min_object_area: int = 100,
        max_object_area: Optional[int] = None,
        simplify_tolerance: float = 1.0,
    ) -> Optional[gpd.GeoDataFrame]:
        """Convert a raster mask to vector polygons.

        Args:
            mask: Binary or probability mask array.
            metadata: Geospatial metadata dictionary.
            threshold: Threshold for binarizing probability masks.
            min_object_area: Minimum polygon area in pixels.
            max_object_area: Maximum polygon area in pixels (optional).
            simplify_tolerance: Tolerance for polygon simplification.

        Returns:
            GeoDataFrame with polygon geometries, or *None* if no valid
            polygons are found.
        """
        if metadata is None or metadata.get("crs") is None:
            logger.warning("No CRS information available for vectorization")
            return None

        if mask.dtype in (np.float32, np.float64):
            mask_arr = (mask > threshold).astype(np.uint8)
        elif np.issubdtype(mask.dtype, np.integer):
            mask_arr = mask.astype(np.int32)
        else:
            mask_arr = (mask > 0).astype(np.uint8)

        transform = metadata.get("transform")
        crs = metadata.get("crs")
        if transform is None:
            logger.warning("No transform available for vectorization")
            return None

        polygons: List = []
        values: List = []

        try:
            for geom, value in shapes(
                mask_arr, mask=(mask_arr > 0), transform=transform
            ):
                if value > 0:
                    poly = shape(geom)
                    pixel_area = poly.area / (transform.a * abs(transform.e))
                    if pixel_area < min_object_area:
                        continue
                    if max_object_area and pixel_area > max_object_area:
                        continue
                    if simplify_tolerance > 0:
                        poly = poly.simplify(
                            simplify_tolerance * abs(transform.a),
                            preserve_topology=True,
                        )
                    if poly.is_valid and not poly.is_empty:
                        polygons.append(poly)
                        values.append(value)
        except (ValueError, TypeError, RuntimeError) as e:
            logger.error("Error during vectorization: %s", e)
            return None

        if not polygons:
            return None

        return gpd.GeoDataFrame(
            {"geometry": polygons, "class": values},
            crs=crs,
        )

    # ------------------------------------------------------------------
    # GeoTIFF / vector save helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _save_geotiff(
        data: np.ndarray,
        output_path: str,
        metadata: Dict,
        dtype: Optional[str] = None,
        compress: str = "lzw",
        nodata: Optional[float] = None,
    ) -> str:
        """Save an array as a GeoTIFF with geospatial metadata.

        Args:
            data: Array to save (2D or 3D in CHW format).
            output_path: Output file path.
            metadata: Metadata dictionary from :meth:`load_geotiff`.
            dtype: Output data type.  If *None*, inferred from *data*.
            compress: Compression method.
            nodata: NoData value.

        Returns:
            Path to the saved file.
        """
        profile = metadata["profile"].copy()
        if dtype is None:
            dtype = str(data.dtype)

        if data.ndim == 2:
            count = 1
            height, width = data.shape
        else:
            count = data.shape[0]
            height, width = data.shape[1], data.shape[2]

        profile.update(
            {
                "dtype": dtype,
                "count": count,
                "height": height,
                "width": width,
                "compress": compress,
            }
        )
        if nodata is not None:
            profile["nodata"] = nodata

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        with rasterio.open(output_path, "w", **profile) as dst:
            if data.ndim == 2:
                dst.write(data, 1)
            else:
                dst.write(data)

        return output_path

    @staticmethod
    def save_vector(
        gdf: gpd.GeoDataFrame,
        output_path: str,
        driver: Optional[str] = None,
    ) -> str:
        """Save a GeoDataFrame to file.

        Args:
            gdf: GeoDataFrame to save.
            output_path: Output file path.
            driver: File driver (auto-detected from extension if *None*).

        Returns:
            Path to the saved file.
        """
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if driver is None:
            ext = os.path.splitext(output_path)[1].lower()
            driver_map = {
                ".geojson": "GeoJSON",
                ".json": "GeoJSON",
                ".gpkg": "GPKG",
                ".shp": "ESRI Shapefile",
                ".parquet": "Parquet",
                ".fgb": "FlatGeobuf",
            }
            driver = driver_map.get(ext, "GeoJSON")
        gdf.to_file(output_path, driver=driver)
        return output_path

    def __repr__(self) -> str:
        return (
            f"ONNXGeoModel(path={self.model_path!r}, task={self.task!r}, "
            f"providers={self.session.get_providers()!r})"
        )


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def onnx_semantic_segmentation(
    input_path: str,
    output_path: str,
    model_path: str,
    output_vector_path: Optional[str] = None,
    threshold: float = 0.5,
    tile_size: int = 1024,
    overlap: int = 128,
    min_object_area: int = 100,
    simplify_tolerance: float = 1.0,
    providers: Optional[List[str]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Perform semantic segmentation using an ONNX model on a GeoTIFF.

    This is a convenience wrapper around :class:`ONNXGeoModel`.

    Args:
        input_path: Path to input GeoTIFF.
        output_path: Path to save output segmentation GeoTIFF.
        model_path: Path to the ONNX model file.
        output_vector_path: Optional path to save vectorised output.
        threshold: Threshold for binary masks.
        tile_size: Tile size for processing large images.
        overlap: Overlap between tiles.
        min_object_area: Minimum object area for vectorization.
        simplify_tolerance: Tolerance for polygon simplification.
        providers: ONNX Runtime execution providers.
        **kwargs: Additional arguments passed to :meth:`ONNXGeoModel.predict`.

    Returns:
        Dictionary with results.

    Example:
        >>> result = onnx_semantic_segmentation(
        ...     "input.tif",
        ...     "output.tif",
        ...     "segformer.onnx",
        ...     output_vector_path="output.geojson",
        ... )
    """
    model = ONNXGeoModel(
        model_path,
        task="semantic-segmentation",
        providers=providers,
        tile_size=tile_size,
        overlap=overlap,
    )
    return model.predict(
        input_path,
        output_path=output_path,
        output_vector_path=output_vector_path,
        threshold=threshold,
        min_object_area=min_object_area,
        simplify_tolerance=simplify_tolerance,
        **kwargs,
    )


def onnx_image_classification(
    input_path: str,
    model_path: str,
    providers: Optional[List[str]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Classify an image using an ONNX model.

    Args:
        input_path: Path to input image or GeoTIFF.
        model_path: Path to the ONNX model file.
        providers: ONNX Runtime execution providers.
        **kwargs: Additional arguments passed to :meth:`ONNXGeoModel.predict`.

    Returns:
        Dictionary with ``class``, ``label`` (if available), and
        ``probabilities``.

    Example:
        >>> result = onnx_image_classification("image.tif", "classifier.onnx")
        >>> print(result["class"], result["label"])
    """
    model = ONNXGeoModel(
        model_path,
        task="image-classification",
        providers=providers,
    )
    return model.predict(input_path, **kwargs)
