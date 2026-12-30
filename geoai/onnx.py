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
from io import BytesIO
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


def _load_pytorch_model_for_onnx(
    model_or_checkpoint: Union[str, os.PathLike, Any],
    task: str,
    architecture: Optional[str],
    encoder_name: Optional[str],
    num_classes: Optional[int],
    in_channels: Optional[int],
    input_shape: Optional[Tuple[int, int, int, int]] = None,
    **kwargs: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Resolve an ``nn.Module`` or GeoAI checkpoint path into an eval model.

    Returns:
        Tuple ``(model, inferred_meta)`` with ``inferred_meta`` containing any
        resolved ``architecture``, ``encoder_name``, ``num_classes``,
        ``in_channels``, and sidecar ``normalization`` loaded from disk.
    """
    import torch

    inferred: Dict[str, Any] = {}
    if isinstance(model_or_checkpoint, torch.nn.Module):
        return model_or_checkpoint, inferred

    if not isinstance(model_or_checkpoint, (str, os.PathLike)):
        raise TypeError(
            "model_or_checkpoint must be a torch.nn.Module or a checkpoint file path, "
            f"got {type(model_or_checkpoint).__name__}."
        )

    ckpt_path = os.fspath(model_or_checkpoint)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    from ._torch_io import _safe_torch_load

    checkpoint = _safe_torch_load(ckpt_path, map_location="cpu")

    # Auto-discover per-checkpoint normalization contract first, then sibling
    # normalization.json sidecar if present.
    abs_ckpt = os.path.abspath(ckpt_path)
    per_ckpt_norm = f"{abs_ckpt}.normalization.json"
    if os.path.isfile(per_ckpt_norm):
        try:
            with open(per_ckpt_norm, "r", encoding="utf-8") as fh:
                contract = json.load(fh)
            if isinstance(contract, dict) and "normalization_stats" in contract:
                if contract["normalization_stats"] is not None:
                    inferred["normalization"] = contract["normalization_stats"]
            elif isinstance(contract, dict):
                inferred["normalization"] = contract
        except (OSError, ValueError):
            pass
    else:
        sidecar_norm_path = os.path.join(
            os.path.dirname(abs_ckpt), "normalization.json"
        )
        if os.path.isfile(sidecar_norm_path):
            try:
                with open(sidecar_norm_path, "r", encoding="utf-8") as fh:
                    inferred["normalization"] = json.load(fh)
            except (OSError, ValueError):
                pass

    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint, inferred

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Unsupported checkpoint payload type: {type(checkpoint).__name__}."
        )

    # Extract hyperparameters / metadata when present
    hparams = checkpoint.get("hyper_parameters", {})
    if not isinstance(hparams, dict):
        hparams = {}

    arch = architecture or checkpoint.get("architecture") or hparams.get("architecture")
    enc = (
        encoder_name
        or checkpoint.get("encoder_name")
        or hparams.get("encoder_name")
        or hparams.get("model_name")
    )
    cls_count = (
        num_classes
        if num_classes is not None
        else checkpoint.get("num_classes", hparams.get("num_classes"))
    )
    ch_count = (
        in_channels
        if in_channels is not None
        else checkpoint.get(
            "num_channels",
            checkpoint.get("in_channels", hparams.get("in_channels")),
        )
    )

    if "model_state_dict" in checkpoint and isinstance(
        checkpoint["model_state_dict"], dict
    ):
        raw_state = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        raw_state = checkpoint["state_dict"]
    else:
        raw_state = checkpoint

    # Strip common wrappers (DataParallel "module." or Lightning "model.")
    cleaned_state: Dict[str, Any] = {}
    for k, v in raw_state.items():
        if not isinstance(v, torch.Tensor):
            continue
        new_k = k[7:] if k.startswith("module.") else k
        cleaned_state[new_k] = v

    if not cleaned_state:
        raise ValueError(f"No tensor weights found in checkpoint {ckpt_path!r}.")

    # Check if Lightning wrapped the inner module under "model."
    if all(
        k.startswith("model.")
        or k.startswith("criterion.")
        or k.startswith("loss_fn.")
        or k.startswith("val_")
        or k.startswith("train_")
        or k.startswith("test_")
        for k in cleaned_state
    ):
        model_only = {
            k[6:]: v for k, v in cleaned_state.items() if k.startswith("model.")
        }
        if model_only:
            cleaned_state = model_only

    task_norm = str(task).lower()
    if ch_count is not None:
        resolved_in_ch = int(ch_count)
    elif input_shape is not None and len(input_shape) >= 2:
        resolved_in_ch = int(input_shape[1])
    else:
        resolved_in_ch = 3
    resolved_num_cls = (
        int(cls_count)
        if cls_count is not None
        else (1 if task_norm == "regression" else 2)
    )

    wrap_regression_squeeze = False

    use_timm_seg = bool(
        kwargs.get(
            "use_timm_model",
            checkpoint.get("use_timm_model", hparams.get("use_timm_model", False)),
        )
    )
    timm_seg_name = (
        kwargs.get("timm_model_name")
        or checkpoint.get("timm_model_name")
        or hparams.get("timm_model_name")
        or enc
    )

    if (
        arch is not None
        and str(arch).lower() == "esrgan"
        or task_norm
        in (
            "super_resolution",
            "super-resolution",
        )
    ):
        from .esrgan import ESRGANGenerator

        esrgan_out_nc = kwargs.get("out_nc", kwargs.get("out_channels", resolved_in_ch))
        esrgan_nf = kwargs.get("nf", kwargs.get("num_features", 64))
        if "nb" in kwargs:
            esrgan_nb = int(kwargs["nb"])
        elif "num_blocks" in kwargs:
            esrgan_nb = int(kwargs["num_blocks"])
        else:
            trunk_indices = {
                int(parts[1])
                for k in cleaned_state
                for parts in (k.split("."),)
                if len(parts) >= 2 and parts[0] == "rrdb_trunk" and parts[1].isdigit()
            }
            esrgan_nb = (max(trunk_indices) + 1) if trunk_indices else 16
        esrgan_gc = kwargs.get("gc", 32)
        model = ESRGANGenerator(
            in_nc=resolved_in_ch,
            out_nc=esrgan_out_nc,
            nf=esrgan_nf,
            nb=esrgan_nb,
            gc=esrgan_gc,
            scale=kwargs.get("scale", 4),
        )
    elif use_timm_seg and timm_seg_name is not None:
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "timm is required to reconstruct pure-timm segmentation checkpoint. "
                "Install with: pip install timm"
            ) from exc

        model = timm.create_model(
            timm_seg_name,
            pretrained=False,
            in_chans=resolved_in_ch,
            num_classes=resolved_num_cls,
        )
    elif arch is not None:
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise ImportError(
                "segmentation-models-pytorch is required to reconstruct "
                f"architecture={arch!r} from checkpoint. "
                "Install with: pip install segmentation-models-pytorch"
            ) from exc

        smp_extra_kwargs: Dict[str, Any] = {}
        for opt_key in (
            "activation",
            "decoder_channels",
            "decoder_use_batchnorm",
            "decoder_attention_type",
            "encoder_depth",
            "upsampling",
            "aux_params",
        ):
            if opt_key in kwargs:
                smp_extra_kwargs[opt_key] = kwargs[opt_key]
            elif opt_key in checkpoint and checkpoint[opt_key] is not None:
                smp_extra_kwargs[opt_key] = checkpoint[opt_key]
            elif opt_key in hparams and hparams[opt_key] is not None:
                smp_extra_kwargs[opt_key] = hparams[opt_key]

        model = smp.create_model(
            arch=arch,
            encoder_name=enc or "resnet34",
            encoder_weights=None,
            in_channels=resolved_in_ch,
            classes=resolved_num_cls,
            **smp_extra_kwargs,
        )
        if task_norm == "regression" and resolved_num_cls == 1:
            wrap_regression_squeeze = True
    elif task_norm in ("classification", "image-classification") and enc is not None:
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "timm is required to reconstruct classification checkpoint. "
                "Install with: pip install timm"
            ) from exc

        model = timm.create_model(
            enc,
            pretrained=False,
            in_chans=resolved_in_ch,
            num_classes=resolved_num_cls,
        )
    else:
        raise ValueError(
            "Cannot infer model architecture from checkpoint. Pass "
            "architecture= (e.g., 'unet', 'esrgan') and/or encoder_name= "
            "(e.g., 'resnet34'), or pass an instantiated torch.nn.Module."
        )

    model.load_state_dict(cleaned_state, strict=kwargs.get("strict", True))

    if wrap_regression_squeeze:

        class _RegressionSqueezeWrapper(torch.nn.Module):
            """Match PixelRegressionModel.forward output shape (N, H, W)."""

            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.inner(x)
                if out.ndim == 4 and out.shape[1] == 1:
                    return out.squeeze(1)
                return out

        model = _RegressionSqueezeWrapper(model)

    inferred.update(
        {
            "architecture": arch,
            "encoder_name": enc,
            "num_classes": resolved_num_cls,
            "in_channels": resolved_in_ch,
        }
    )
    return model, inferred


def _normalize_export_metadata_norm(
    normalization: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Canonicalize normalization metadata for ``.onnx.json`` sidecar."""
    if normalization is None:
        return None
    norm = dict(normalization)
    out: Dict[str, Any] = {}
    mean = norm.get("mean", norm.get("means"))
    std = norm.get("std", norm.get("stds"))
    if mean is not None:
        out["mean"] = [float(v) for v in mean]
    if std is not None:
        out["std"] = [float(v) for v in std]
    if "scale" in norm and norm["scale"] is not None:
        out["scale"] = float(norm["scale"])
    elif "rescale_factor" in norm and norm["rescale_factor"] is not None:
        out["scale"] = float(norm["rescale_factor"])
    if "p_low" in norm and norm["p_low"] is not None:
        out["p_low"] = [float(v) for v in norm["p_low"]]
    if "p_high" in norm and norm["p_high"] is not None:
        out["p_high"] = [float(v) for v in norm["p_high"]]
    mins_raw = norm.get("mins", norm.get("min"))
    maxs_raw = norm.get("maxs", norm.get("max"))
    if mins_raw is not None:
        out["mins"] = [float(v) for v in mins_raw]
    if maxs_raw is not None:
        out["maxs"] = [float(v) for v in maxs_raw]
    if "nodata" in norm and norm["nodata"] is not None:
        out["nodata"] = float(norm["nodata"])
    method = norm.get("method", norm.get("mode"))
    if method is not None:
        out["method"] = str(method)
    elif "p_low" in out and "p_high" in out:
        out["method"] = "percentile"
    elif "mean" in out and "std" in out:
        out["method"] = "zscore"
    elif "mins" in out and "maxs" in out:
        out["method"] = "minmax"
    return out


def export_pytorch_to_onnx(
    model_or_checkpoint: Union[str, os.PathLike, Any],
    output_path: str,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    task: str = "segmentation",
    architecture: Optional[str] = None,
    encoder_name: Optional[str] = None,
    num_classes: Optional[int] = None,
    in_channels: Optional[int] = None,
    normalization: Optional[Dict[str, Any]] = None,
    box_format: Optional[str] = None,
    opset_version: int = 17,
    dynamic_axes: Union[bool, Dict[str, Dict[int, str]]] = True,
    quantize: Optional[str] = None,
    verify_parity: bool = True,
    parity_atol: float = 1e-3,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Export a native PyTorch model or GeoAI checkpoint to ONNX format.

    Supports passing a live ``torch.nn.Module`` directly or a saved GeoAI
    checkpoint path (SMP, timm, regression, or ESRGAN loaded safely via
    ``weights_only=True``). Writes a companion ``<output_path>.json`` metadata
    sidecar describing task, input shape, channels, classes, normalization,
    box format, and opset version, and optionally quantizes and verifies
    numerical parity against ONNX Runtime.

    Args:
        model_or_checkpoint: Instantiated ``torch.nn.Module`` or path to a
            saved PyTorch / GeoAI checkpoint file.
        output_path: Destination ``.onnx`` file path.
        input_shape: Dummy input tensor shape ``(N, C, H, W)``. Defaults to
            ``(1, 3, 256, 256)``.
        task: Model task (for example ``"segmentation"``, ``"regression"``,
            ``"classification"``, ``"object-detection"``, or
            ``"super_resolution"``). Defaults to ``"segmentation"``.
        architecture: Optional architecture name (for example ``"unet"``,
            ``"deeplabv3plus"``, ``"esrgan"``) used when reconstructing from a
            checkpoint path.
        encoder_name: Optional encoder/backbone name (for example
            ``"resnet34"``) used when reconstructing from a checkpoint path.
        num_classes: Optional number of output classes/channels. Inferred from
            the dry forward pass when omitted.
        in_channels: Optional number of input channels. Overrides
            ``input_shape[1]`` when explicitly provided.
        normalization: Optional normalization dict containing keys such as
            ``mean``, ``std``, ``scale``, ``method``, ``p_low``, or ``p_high``.
            Auto-loaded from a sibling ``normalization.json`` if present next
            to a checkpoint path and omitted here.
        box_format: Optional bounding-box format for object detectors (for
            example ``"cxcywh_norm"``, ``"xyxy_px"``, or ``"xyxy_norm"``).
        opset_version: ONNX opset version. Defaults to 17.
        dynamic_axes: If True, exports with dynamic ``batch``, ``height``, and
            ``width`` axes. If False, exports static shapes. May also be an
            explicit ``dict`` forwarded to ``torch.onnx.export``.
        quantize: Optional post-export quantization mode: ``"fp16"`` (requires
            ``onnxconverter-common``), ``"int8"`` (dynamic quantization via
            ``onnxruntime.quantization``), or None.
        verify_parity: If True and ``onnxruntime`` is installed, runs the dummy
            input through both PyTorch and ONNX Runtime and reports the maximum
            absolute difference. Defaults to True.
        parity_atol: Absolute tolerance for ``parity_ok`` in the returned
            report. Defaults to ``1e-3``.
        **kwargs: Extra keyword arguments forwarded to checkpoint loading.

    Returns:
        Dictionary with keys:
            - ``onnx_path``: Absolute path to the exported ``.onnx`` file.
            - ``metadata_path``: Absolute path to the ``.onnx.json`` sidecar.
            - ``max_abs_diff``: Maximum absolute difference vs. PyTorch output
              (or None when ``verify_parity=False`` or ``onnxruntime`` is not
              installed).
            - ``parity_ok``: Boolean indicating ``max_abs_diff <= parity_atol``
              (or None when parity was not checked).

    Raises:
        ImportError: If ``torch``, ``onnx``, or a requested quantization
            dependency is missing.
        FileNotFoundError: If ``model_or_checkpoint`` is a path that does not
            exist.
        ValueError: If ``input_shape``, ``quantize``, or checkpoint
            reconstruction parameters are invalid.
    """
    import inspect

    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to export models to ONNX.") from exc

    try:
        import onnx  # noqa: F811
    except ImportError as exc:
        raise ImportError(
            "The 'onnx' package is required for ONNX export. "
            "Install it with: pip install geoai-py[onnx]"
        ) from exc

    if len(input_shape) != 4:
        raise ValueError(
            f"input_shape must be a 4-tuple (N, C, H, W), got {input_shape}."
        )

    if quantize is not None and str(quantize).lower() not in ("fp16", "int8"):
        raise ValueError(
            f"Unsupported quantize mode: {quantize!r}. Use 'fp16', 'int8', or None."
        )

    import copy

    is_live_module = isinstance(model_or_checkpoint, torch.nn.Module)
    model, inferred = _load_pytorch_model_for_onnx(
        model_or_checkpoint=model_or_checkpoint,
        task=task,
        architecture=architecture,
        encoder_name=encoder_name,
        num_classes=num_classes,
        in_channels=in_channels,
        input_shape=input_shape,
        **kwargs,
    )

    # Isolate caller-owned live modules so moving to CPU and eval() never
    # mutates the caller's training state or device placement.
    if is_live_module:
        export_model = copy.deepcopy(model).to("cpu").eval()
    else:
        export_model = model.to("cpu").eval()

    resolved_in_channels = (
        int(in_channels)
        if in_channels is not None
        else int(inferred.get("in_channels", input_shape[1]))
    )
    resolved_shape = (
        int(input_shape[0]),
        resolved_in_channels,
        int(input_shape[2]),
        int(input_shape[3]),
    )
    dummy_input = torch.randn(*resolved_shape, dtype=torch.float32)

    task_norm = str(task).lower()

    with torch.no_grad():
        dry_output = export_model(dummy_input)

    if isinstance(dry_output, dict) and task_norm == "object-detection":
        logits_key = (
            "logits"
            if "logits" in dry_output
            else ("pred_logits" if "pred_logits" in dry_output else None)
        )
        boxes_key = (
            "pred_boxes"
            if "pred_boxes" in dry_output
            else ("boxes" if "boxes" in dry_output else None)
        )
        if logits_key is not None and boxes_key is not None:
            ordered_keys = [logits_key, boxes_key]

            class _OrderedDictOutputWrapper(torch.nn.Module):
                """Emit detector dict outputs in canonical (logits, pred_boxes) order."""

                def __init__(self, inner: torch.nn.Module, keys: List[str]) -> None:
                    super().__init__()
                    self.inner = inner
                    self._keys = tuple(keys)

                def forward(self, x: torch.Tensor):
                    out = self.inner(x)
                    return tuple(out[k] for k in self._keys)

            export_model = _OrderedDictOutputWrapper(export_model, ordered_keys)
            pt_outputs = [dry_output[k].detach().cpu().numpy() for k in ordered_keys]
        else:
            pt_outputs = [v.detach().cpu().numpy() for v in dry_output.values()]
    elif isinstance(dry_output, (tuple, list)):
        pt_outputs = [t.detach().cpu().numpy() for t in dry_output]
    elif isinstance(dry_output, dict):
        pt_outputs = [v.detach().cpu().numpy() for v in dry_output.values()]
    else:
        pt_outputs = [dry_output.detach().cpu().numpy()]

    det_has_bg: Optional[bool] = None
    if task_norm == "object-detection":
        explicit_bg = kwargs.get("has_background_class")
        logits_dim = int(pt_outputs[0].shape[-1]) if pt_outputs[0].ndim >= 2 else None
        if explicit_bg is not None:
            det_has_bg = bool(explicit_bg)
        elif num_classes is not None and logits_dim is not None:
            det_has_bg = logits_dim == int(num_classes) + 1
        else:
            det_has_bg = False

        if num_classes is not None:
            resolved_num_classes = int(num_classes)
            if logits_dim is not None:
                expected_dim = resolved_num_classes + (1 if det_has_bg else 0)
                if logits_dim != expected_dim:
                    raise ValueError(
                        f"Object-detection logits last dimension ({logits_dim}) "
                        f"conflicts with num_classes={resolved_num_classes} and "
                        f"has_background_class={det_has_bg} (expected {expected_dim})."
                    )
        elif logits_dim is not None:
            resolved_num_classes = max(1, logits_dim - (1 if det_has_bg else 0))
        else:
            resolved_num_classes = int(inferred.get("num_classes", 1))
    else:
        resolved_num_classes = num_classes
        if resolved_num_classes is None:
            first_out = pt_outputs[0]
            if task_norm == "regression" and first_out.ndim == 3:
                resolved_num_classes = 1
            elif first_out.ndim >= 2:
                resolved_num_classes = int(first_out.shape[1])
            else:
                resolved_num_classes = int(inferred.get("num_classes", 1))

    input_names = ["pixel_values"]
    if len(pt_outputs) == 1:
        output_names = (
            ["logits"]
            if task_norm
            in (
                "segmentation",
                "semantic-segmentation",
                "classification",
                "image-classification",
            )
            else ["output"]
        )
    elif task_norm == "object-detection" and len(pt_outputs) == 2:
        output_names = ["logits", "pred_boxes"]
    else:
        output_names = [f"output_{i}" for i in range(len(pt_outputs))]

    resolved_dynamic_axes: Optional[Dict[str, Dict[int, str]]]
    if isinstance(dynamic_axes, dict):
        resolved_dynamic_axes = dynamic_axes
    elif dynamic_axes:
        resolved_dynamic_axes = {
            input_names[0]: {0: "batch", 2: "height", 3: "width"},
        }
        for name, arr in zip(output_names, pt_outputs):
            if arr.ndim == 4:
                resolved_dynamic_axes[name] = {0: "batch", 2: "height", 3: "width"}
            else:
                resolved_dynamic_axes[name] = {0: "batch"}
    else:
        resolved_dynamic_axes = None

    out_abs = os.path.abspath(output_path)
    meta_abs = out_abs + ".json"
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    export_kwargs: Dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": resolved_dynamic_axes,
        "opset_version": int(opset_version),
        "do_constant_folding": True,
    }
    export_sig = inspect.signature(torch.onnx.export)
    if "dynamo" in export_sig.parameters:
        export_kwargs["dynamo"] = False

    import shutil
    import tempfile

    if os.path.isdir(out_abs):
        raise IsADirectoryError(f"ONNX output_path is a directory: {out_abs}")
    if os.path.isdir(meta_abs):
        raise IsADirectoryError(
            f"ONNX metadata sidecar path is a directory: {meta_abs}"
        )

    staged_dir: Optional[str] = None
    max_abs_diff: Optional[float] = None
    parity_ok: Optional[bool] = None

    try:
        staged_dir = tempfile.mkdtemp(
            dir=out_dir or ".",
            prefix=f".{os.path.basename(out_abs)}.stage.",
        )
        onnx_basename = os.path.basename(out_abs)
        meta_basename = os.path.basename(meta_abs)
        staged_onnx = os.path.join(staged_dir, onnx_basename)
        staged_meta = os.path.join(staged_dir, meta_basename)

        torch.onnx.export(export_model, dummy_input, staged_onnx, **export_kwargs)

        # Validate by path so large (>2 GiB) graphs with external weight files
        # are checked without loading the full model into protobuf memory.
        onnx.checker.check_model(staged_onnx)

        if quantize is not None:
            q_mode = str(quantize).lower()
            if q_mode == "fp16":
                try:
                    from onnxconverter_common import float16
                except ImportError as exc:
                    raise ImportError(
                        "FP16 quantization requires 'onnxconverter-common'. "
                        "Install with: pip install onnxconverter-common"
                    ) from exc
                onnx_model = onnx.load(staged_onnx)
                fp16_model = float16.convert_float_to_float16(
                    onnx_model, keep_io_types=True
                )
                onnx.save(fp16_model, staged_onnx)
            elif q_mode == "int8":
                try:
                    from onnxruntime.quantization import QuantType, quantize_dynamic
                except ImportError as exc:
                    raise ImportError(
                        "INT8 quantization requires 'onnxruntime'. "
                        "Install with: pip install onnxruntime"
                    ) from exc
                staged_quant = os.path.join(staged_dir, f".int8.{onnx_basename}")
                quantize_dynamic(
                    model_input=staged_onnx,
                    model_output=staged_quant,
                    weight_type=QuantType.QUInt8,
                )
                os.replace(staged_quant, staged_onnx)

        if normalization is not None:
            raw_norm_source = normalization
        else:
            inferred_norm = inferred.get("normalization")
            if isinstance(inferred_norm, dict):
                # Training datasets apply_normalization on raw pixels without scaling;
                # ignore any informational scale/rescale_factor in auto-loaded sidecars.
                raw_norm_source = {
                    k: v
                    for k, v in inferred_norm.items()
                    if k not in ("scale", "rescale_factor")
                }
            else:
                raw_norm_source = inferred_norm
        resolved_norm = _normalize_export_metadata_norm(raw_norm_source)
        resolved_box_format = box_format

        meta: Dict[str, Any] = {
            "task": task,
            "input_shape": list(resolved_shape),
            "input_height": int(resolved_shape[2]),
            "input_width": int(resolved_shape[3]),
            "input_channels": int(resolved_in_channels),
            "in_channels": int(resolved_in_channels),
            "num_classes": int(resolved_num_classes),
            "opset_version": int(opset_version),
            "output_names": output_names,
            "normalization": resolved_norm,
            "box_format": resolved_box_format,
        }
        if task_norm == "object-detection":
            meta["has_background_class"] = bool(det_has_bg)
            meta["num_labels"] = int(resolved_num_classes)
        if architecture or inferred.get("architecture"):
            meta["architecture"] = architecture or inferred.get("architecture")
        if encoder_name or inferred.get("encoder_name"):
            meta["encoder_name"] = encoder_name or inferred.get("encoder_name")
        if quantize is not None:
            meta["quantize"] = str(quantize).lower()

        # Mirror normalization keys for direct compatibility with ONNXGeoModel
        if resolved_norm:
            if "mean" in resolved_norm:
                meta["image_mean"] = resolved_norm["mean"]
            if "std" in resolved_norm:
                meta["image_std"] = resolved_norm["std"]
            if "scale" in resolved_norm:
                meta["rescale_factor"] = resolved_norm["scale"]

        with open(staged_meta, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        if verify_parity:
            try:
                import onnxruntime as ort

                sess = ort.InferenceSession(
                    staged_onnx, providers=["CPUExecutionProvider"]
                )
                ort_in_name = sess.get_inputs()[0].name
                ort_outputs = sess.run(None, {ort_in_name: dummy_input.numpy()})
                ort_arrays = [np.asarray(arr) for arr in ort_outputs]
                if len(pt_outputs) != len(ort_arrays):
                    parity_ok = False
                    max_abs_diff = None
                    logger.warning(
                        "ONNX parity check failed: output count mismatch "
                        "(PyTorch=%d vs ONNX=%d)",
                        len(pt_outputs),
                        len(ort_arrays),
                    )
                elif any(
                    pt_arr.shape != ort_arr.shape
                    for pt_arr, ort_arr in zip(pt_outputs, ort_arrays)
                ):
                    parity_ok = False
                    max_abs_diff = None
                    logger.warning(
                        "ONNX parity check failed: output shape mismatch "
                        "(PyTorch=%s vs ONNX=%s)",
                        [arr.shape for arr in pt_outputs],
                        [arr.shape for arr in ort_arrays],
                    )
                else:
                    diffs: List[float] = []
                    parity_failed_nonfinite = False
                    for pt_arr, ort_arr in zip(pt_outputs, ort_arrays):
                        if pt_arr.size == 0:
                            diffs.append(0.0)
                        elif pt_arr.dtype == np.bool_ or ort_arr.dtype == np.bool_:
                            matched = bool(
                                np.array_equal(
                                    pt_arr.astype(bool), ort_arr.astype(bool)
                                )
                            )
                            diffs.append(0.0 if matched else float("inf"))
                            if not matched:
                                parity_failed_nonfinite = True
                        elif np.issubdtype(pt_arr.dtype, np.integer) and np.issubdtype(
                            ort_arr.dtype, np.integer
                        ):
                            if pt_arr.dtype.kind == ort_arr.dtype.kind:
                                if np.array_equal(pt_arr, ort_arr):
                                    diffs.append(0.0)
                                else:
                                    hi = np.maximum(pt_arr, ort_arr).astype(np.uint64)
                                    lo = np.minimum(pt_arr, ort_arr).astype(np.uint64)
                                    diffs.append(float(int(np.max(hi - lo))))
                            else:
                                max_int_diff = max(
                                    (
                                        abs(int(a) - int(b))
                                        for a, b in zip(
                                            pt_arr.ravel().tolist(),
                                            ort_arr.ravel().tolist(),
                                        )
                                    ),
                                    default=0,
                                )
                                diffs.append(float(max_int_diff))
                        else:
                            pt_f = pt_arr.astype(np.float64, copy=False)
                            ort_f = ort_arr.astype(np.float64, copy=False)
                            pt_fin = np.isfinite(pt_f)
                            ort_fin = np.isfinite(ort_f)
                            if not np.array_equal(pt_fin, ort_fin):
                                parity_failed_nonfinite = True
                                diffs.append(float("inf"))
                            else:
                                if not np.all(pt_fin):
                                    nonfin_ok = (
                                        np.array_equal(np.isnan(pt_f), np.isnan(ort_f))
                                        and np.array_equal(
                                            np.isposinf(pt_f), np.isposinf(ort_f)
                                        )
                                        and np.array_equal(
                                            np.isneginf(pt_f), np.isneginf(ort_f)
                                        )
                                    )
                                    if not nonfin_ok:
                                        parity_failed_nonfinite = True
                                        diffs.append(float("inf"))
                                        continue
                                if np.any(pt_fin):
                                    diffs.append(
                                        float(
                                            np.max(
                                                np.abs(pt_f[pt_fin] - ort_f[ort_fin])
                                            )
                                        )
                                    )
                                else:
                                    diffs.append(0.0)

                    if parity_failed_nonfinite or any(
                        not np.isfinite(d) for d in diffs
                    ):
                        max_abs_diff = float("inf")
                        parity_ok = False
                    else:
                        max_abs_diff = max(diffs) if diffs else 0.0
                        parity_ok = bool(max_abs_diff <= parity_atol)
                    if not parity_ok:
                        logger.warning(
                            "ONNX numerical parity exceeded tolerance: max_abs_diff=%.6g > atol=%.6g",
                            max_abs_diff,
                            parity_atol,
                        )
            except ImportError:
                logger.info(
                    "onnxruntime not installed; skipping ONNX parity verification."
                )

        # Scope any external weight files written next to staged_onnx with the
        # graph basename prefix and rewrite external_data locations (without
        # loading >2 GiB weights into RAM) so sibling exports never collide.
        extra_names = sorted(
            name
            for name in os.listdir(staged_dir)
            if name not in (onnx_basename, meta_basename)
            and not name.startswith(".int8.")
        )
        ext_prefix = f"{onnx_basename}.ext_"
        ext_rename_map: Dict[str, str] = {}
        if extra_names:
            # Always prepend ext_prefix so the mapping is strictly injective and
            # strictly increases filename length; renaming longest names first
            # avoids any collision even if an input already starts with ext_prefix.
            for name in extra_names:
                ext_rename_map[name] = f"{ext_prefix}{name}"
            proto = onnx.load(staged_onnx, load_external_data=False)

            def _rewrite_tensor_ext(tensor_proto: Any) -> bool:
                changed = False
                for entry in getattr(tensor_proto, "external_data", ()):
                    if entry.key == "location":
                        loc_base = os.path.basename(entry.value)
                        if loc_base in ext_rename_map:
                            entry.value = ext_rename_map[loc_base]
                            changed = True
                return changed

            def _rewrite_graph_ext(graph_proto: Any) -> bool:
                if graph_proto is None:
                    return False
                changed = False
                for init in getattr(graph_proto, "initializer", ()):
                    if _rewrite_tensor_ext(init):
                        changed = True
                for sparse_init in getattr(graph_proto, "sparse_initializer", ()):
                    for field in ("values", "indices"):
                        tp = getattr(sparse_init, field, None)
                        if tp is not None and _rewrite_tensor_ext(tp):
                            changed = True
                for node in getattr(graph_proto, "node", ()):
                    for attr in getattr(node, "attribute", ()):
                        attr_t = getattr(attr, "t", None)
                        if attr_t is not None and _rewrite_tensor_ext(attr_t):
                            changed = True
                        for tp in getattr(attr, "tensors", ()):
                            if _rewrite_tensor_ext(tp):
                                changed = True
                        attr_g = getattr(attr, "g", None)
                        if attr_g is not None and (
                            getattr(attr_g, "node", ())
                            or getattr(attr_g, "initializer", ())
                        ):
                            if _rewrite_graph_ext(attr_g):
                                changed = True
                        for sub_g in getattr(attr, "graphs", ()):
                            if _rewrite_graph_ext(sub_g):
                                changed = True
                return changed

            rewritten = _rewrite_graph_ext(getattr(proto, "graph", None))
            if rewritten:
                onnx.save(proto, staged_onnx)
            for old_name in sorted(ext_rename_map, key=len, reverse=True):
                new_name = ext_rename_map[old_name]
                os.replace(
                    os.path.join(staged_dir, old_name),
                    os.path.join(staged_dir, new_name),
                )
            if rewritten:
                onnx.checker.check_model(staged_onnx)
            extra_names = [ext_rename_map[n] for n in extra_names]

        publish_pairs: List[Tuple[str, str]] = [
            (os.path.join(staged_dir, name), os.path.join(out_dir or ".", name))
            for name in extra_names
        ]
        publish_pairs.append((staged_onnx, out_abs))
        publish_pairs.append((staged_meta, meta_abs))

        for _, dst_p in publish_pairs:
            if os.path.isdir(dst_p):
                raise IsADirectoryError(
                    f"ONNX publication target is a directory: {dst_p}"
                )

        # Backup existing targets before installing replacements; record each
        # backup immediately so rollback restores it even if installation fails,
        # and retain unrestored backups if rollback itself cannot restore them.
        backup_dir = os.path.join(staged_dir, ".backups")
        os.makedirs(backup_dir, exist_ok=True)
        backups_moved: List[Tuple[str, str]] = []
        newly_installed: List[str] = []
        committed = False
        rollback_complete = False
        try:
            for idx_p, (src_p, dst_p) in enumerate(publish_pairs):
                had_existing = os.path.lexists(dst_p)
                if had_existing:
                    bak_p = os.path.join(backup_dir, f"bak_{idx_p}")
                    backups_moved.append((dst_p, bak_p))
                    os.replace(dst_p, bak_p)
                else:
                    newly_installed.append(dst_p)
                os.replace(src_p, dst_p)
            committed = True
        except BaseException as pub_exc:
            rollback_errors: List[str] = []
            for dst_p in reversed(newly_installed):
                try:
                    if os.path.lexists(dst_p):
                        os.remove(dst_p)
                except OSError as rb_exc:
                    rollback_errors.append(f"remove {dst_p}: {rb_exc}")
            for dst_p, bak_p in reversed(backups_moved):
                try:
                    if os.path.lexists(bak_p):
                        os.replace(bak_p, dst_p)
                except OSError as rb_exc:
                    rollback_errors.append(
                        f"restore {dst_p} from retained backup {bak_p}: {rb_exc}"
                    )
            if rollback_errors:
                logger.error(
                    "ONNX publish rollback could not restore all artifacts; "
                    "backups retained in %s: %s",
                    backup_dir,
                    "; ".join(rollback_errors),
                )
                if isinstance(pub_exc, Exception):
                    raise RuntimeError(
                        f"ONNX publication failed ({pub_exc}) and rollback could "
                        f"not restore all backups (retained in {backup_dir}): "
                        + "; ".join(rollback_errors)
                    ) from pub_exc
                raise
            rollback_complete = True
            raise
    finally:
        if staged_dir is not None and os.path.isdir(staged_dir):
            retain_backups = (
                "backups_moved" in locals()
                and any(os.path.lexists(bak_p) for _, bak_p in backups_moved)
                and not committed
                and not rollback_complete
            )
            if retain_backups:
                for entry in os.listdir(staged_dir):
                    if entry == ".backups":
                        continue
                    entry_p = os.path.join(staged_dir, entry)
                    try:
                        if os.path.isdir(entry_p):
                            shutil.rmtree(entry_p, ignore_errors=True)
                        else:
                            os.remove(entry_p)
                    except OSError:
                        pass
            else:
                shutil.rmtree(staged_dir, ignore_errors=True)

    logger.info("PyTorch model exported to ONNX: %s", out_abs)
    logger.info("Metadata sidecar saved to: %s", meta_abs)

    return {
        "onnx_path": out_abs,
        "metadata_path": meta_abs,
        "max_abs_diff": max_abs_diff,
        "parity_ok": parity_ok,
    }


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
        nms_iou_threshold: float = 0.5,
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
            nms_iou_threshold: IoU threshold in ``[0.0, 1.0]`` for non-maximum
                suppression when merging tiled object detections. Defaults to
                0.5.

        Raises:
            FileNotFoundError: If *model_path* does not exist.
            ImportError: If onnxruntime is not installed.
            ValueError: If *nms_iou_threshold* is not finite or outside
                ``[0.0, 1.0]``.
        """
        _check_onnx_deps()
        import onnxruntime as ort

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        nms_val = float(nms_iou_threshold)
        if not np.isfinite(nms_val) or not (0.0 <= nms_val <= 1.0):
            raise ValueError(
                "nms_iou_threshold must be a finite number in [0.0, 1.0], "
                f"got {nms_iou_threshold!r}."
            )

        self.model_path = os.path.abspath(model_path)
        self.tile_size = tile_size
        self.overlap = overlap
        self.nms_iou_threshold = nms_val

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
                band_indices = [int(b) for b in bands]
            else:
                data = src.read(window=window)
                band_indices = list(range(1, data.shape[0] + 1))

            nd_mask = (
                ~np.isfinite(data)
                if np.issubdtype(data.dtype, np.floating)
                else np.zeros(data.shape, dtype=bool)
            )
            if hasattr(src, "read_masks"):
                # Rasterio read_masks respects internal masks, .msk sidecars, alpha
                # bands, and numeric nodata precedence natively.
                valid_masks = src.read_masks(band_indices, window=window)
                if valid_masks.shape == data.shape:
                    nd_mask |= valid_masks == 0
            else:
                nodatavals = getattr(src, "nodatavals", None)
                src_nd_fallback = getattr(src, "nodata", None)
                for out_idx, b_1based in enumerate(band_indices):
                    b_nd = (
                        nodatavals[b_1based - 1]
                        if nodatavals is not None
                        and 0 <= b_1based - 1 < len(nodatavals)
                        else src_nd_fallback
                    )
                    if b_nd is None:
                        b_nd = src_nd_fallback
                    if b_nd is not None:
                        try:
                            is_nan = bool(np.isnan(b_nd))
                        except (TypeError, ValueError):
                            is_nan = False
                        if not is_nan:
                            if np.issubdtype(data.dtype, np.floating):
                                nd_mask[out_idx] |= data[out_idx] == data.dtype.type(
                                    b_nd
                                )
                            else:
                                nd_mask[out_idx] |= data[out_idx] == b_nd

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
            if bool(np.any(nd_mask)):
                metadata["nodata_mask"] = nd_mask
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
        nodata_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Prepare a CHW array for the ONNX model.

        Honors declared multi-band channel counts and shared raster
        normalization metadata (including combined ``scale`` and z-score
        statistics, plus GeoTIFF source NoData masking). Falls back to the
        legacy 3-channel RGB image-processor path when no multi-band or
        raster-normalization contract is present.

        Args:
            data: Image array in CHW (or HW) format.
            target_height: Target height.  Defaults to model metadata.
            target_width: Target width.  Defaults to model metadata.
            nodata_mask: Optional boolean mask (CHW or HW) marking invalid
                source pixels to zero-fill and exclude from bilinear resize.

        Returns:
            Numpy array of shape ``(1, C, H, W)`` ready for the ONNX session.
        """
        # Lazy import to avoid QGIS opencv conflicts
        import cv2

        meta = getattr(self, "metadata", None) or {}
        norm_meta = (
            meta.get("normalization")
            if isinstance(meta.get("normalization"), dict)
            else {}
        )
        rescale_factor = meta.get("rescale_factor", norm_meta.get("scale"))
        norm_method = str(norm_meta.get("method", norm_meta.get("mode", ""))).lower()
        has_range_bounds = (
            ("p_low" in norm_meta and "p_high" in norm_meta)
            or ("mins" in norm_meta and "maxs" in norm_meta)
            or ("min" in norm_meta and "max" in norm_meta)
        )
        has_zscore_stats = ("mean" in norm_meta and "std" in norm_meta) or (
            "means" in norm_meta and "stds" in norm_meta
        )

        expected_c_raw = meta.get("in_channels", meta.get("input_channels"))
        if expected_c_raw is None:
            in_shape = getattr(self, "input_shape", None)
            if (
                isinstance(in_shape, (list, tuple))
                and len(in_shape) == 4
                and isinstance(in_shape[1], int)
                and in_shape[1] > 0
            ):
                expected_c_raw = in_shape[1]
        expected_c = int(expected_c_raw) if expected_c_raw is not None else None

        has_raster_norm = bool(norm_meta) and (
            has_range_bounds
            or (
                has_zscore_stats
                and (
                    norm_method in ("welford", "zscore", "both")
                    or "scale" in norm_meta
                    or rescale_factor is None
                    or (expected_c is not None and expected_c != 3)
                )
            )
        )
        is_native_multiband = expected_c is not None and expected_c != 3

        # CHW -> HWC
        if data.ndim == 3:
            img = data.transpose(1, 2, 0)
        else:
            img = data

        if has_raster_norm or is_native_multiband:
            if img.ndim == 2:
                img = img[..., np.newaxis]

            # Align optional source NoData mask to HWC shape matching img
            nd_hwc: Optional[np.ndarray] = None
            if nodata_mask is not None:
                nd_arr = np.asarray(nodata_mask, dtype=bool)
                if nd_arr.ndim == 3:
                    nd_hwc = nd_arr.transpose(1, 2, 0)
                elif nd_arr.ndim == 2:
                    nd_hwc = np.broadcast_to(nd_arr[..., np.newaxis], img.shape).copy()

            if expected_c is not None:
                if img.shape[-1] > expected_c:
                    img = img[..., :expected_c]
                    if nd_hwc is not None:
                        nd_hwc = nd_hwc[..., :expected_c]
                elif img.shape[-1] < expected_c:
                    pad_c = expected_c - img.shape[-1]
                    pad_zeros = np.zeros(
                        (img.shape[0], img.shape[1], pad_c), dtype=img.dtype
                    )
                    img = np.concatenate([img, pad_zeros], axis=-1)
                    if nd_hwc is not None:
                        # Keep genuine source NoData separate from raw-zero channel
                        # padding so missing bands match training normalization behavior.
                        nd_hwc = np.concatenate(
                            [
                                nd_hwc,
                                np.zeros(
                                    (img.shape[0], img.shape[1], pad_c), dtype=bool
                                ),
                            ],
                            axis=-1,
                        )

            # Capture non-finite and configured/source NoData mask BEFORE scaling
            invalid_mask = (
                ~np.isfinite(img)
                if np.issubdtype(img.dtype, np.floating)
                else np.zeros(img.shape, dtype=bool)
            )
            if nd_hwc is not None and nd_hwc.shape == img.shape:
                invalid_mask |= nd_hwc
            norm_nd = norm_meta.get("nodata")
            if norm_nd is not None:
                try:
                    is_nan_nd = bool(np.isnan(norm_nd))
                except (TypeError, ValueError):
                    is_nan_nd = False
                if not is_nan_nd:
                    if np.issubdtype(img.dtype, np.floating):
                        invalid_mask |= img == img.dtype.type(norm_nd)
                    else:
                        invalid_mask |= img == norm_nd

            has_invalid = bool(np.any(invalid_mask))

            if has_raster_norm:
                from .utils.normalization import apply_normalization

                if rescale_factor is not None and float(rescale_factor) != 1.0:
                    img_work = img.astype(np.float64) * float(rescale_factor)
                    # Strip nodata from norm_meta when passing pre-scaled values;
                    # raw nodata pixels are already captured in invalid_mask.
                    norm_for_apply = {
                        k: v for k, v in norm_meta.items() if k != "nodata"
                    }
                    img = apply_normalization(
                        img_work, norm_for_apply, channel_first=False
                    )
                else:
                    img = apply_normalization(img, norm_meta, channel_first=False)
            else:
                if rescale_factor is not None:
                    img = (img.astype(np.float64) * float(rescale_factor)).astype(
                        np.float32
                    )
                elif img.dtype == np.uint8:
                    img = img.astype(np.float32) / 255.0
                else:
                    img = img.astype(np.float32, copy=True)

                do_normalize = meta.get("do_normalize", True)
                image_mean = meta.get("image_mean")
                image_std = meta.get("image_std")
                if do_normalize and image_mean is not None and image_std is not None:
                    mean_arr = np.asarray(image_mean, dtype=np.float32).reshape(
                        1, 1, -1
                    )
                    std_arr = np.asarray(image_std, dtype=np.float32).reshape(1, 1, -1)
                    if (
                        mean_arr.shape[-1] == img.shape[-1]
                        and std_arr.shape[-1] == img.shape[-1]
                    ):
                        img = (img - mean_arr) / np.where(std_arr == 0, 1.0, std_arr)

            if has_invalid:
                img = img.copy()
                img[invalid_mask] = 0.0

            th = target_height or self._model_height
            tw = target_width or self._model_width
            if th and tw and (img.shape[0] != th or img.shape[1] != tw):

                def _resize_hwc(arr_hwc: np.ndarray) -> np.ndarray:
                    if arr_hwc.shape[-1] <= 4:
                        res = cv2.resize(
                            arr_hwc, (tw, th), interpolation=cv2.INTER_LINEAR
                        )
                        if res.ndim == 2:
                            res = res[..., np.newaxis]
                        return res.astype(np.float32, copy=False)
                    return np.stack(
                        [
                            cv2.resize(
                                arr_hwc[..., c],
                                (tw, th),
                                interpolation=cv2.INTER_LINEAR,
                            )
                            for c in range(arr_hwc.shape[-1])
                        ],
                        axis=-1,
                    ).astype(np.float32, copy=False)

                if has_invalid:
                    valid_w = (~invalid_mask).astype(np.float32)
                    resized_num = _resize_hwc(img)
                    resized_w = _resize_hwc(valid_w)
                    img = np.where(
                        resized_w > 1e-6,
                        resized_num / np.maximum(resized_w, 1e-6),
                        0.0,
                    ).astype(np.float32, copy=False)
                else:
                    img = _resize_hwc(img)

            return img.transpose(2, 0, 1)[np.newaxis, ...]

        # Legacy image-processor path: ensure 3 channels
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
        if rescale_factor is not None:
            img = img.astype(np.float32) * float(rescale_factor)
        else:
            img = img.astype(np.float32) / 255.0

        # Apply ImageNet / processor channel normalization when present in metadata
        do_normalize = meta.get("do_normalize", True)
        image_mean = meta.get("image_mean", norm_meta.get("mean"))
        image_std = meta.get("image_std", norm_meta.get("std"))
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
        *,
        nms_iou_threshold: Optional[float] = None,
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
            nms_iou_threshold: Optional keyword-only IoU threshold override in
                ``[0.0, 1.0]`` for non-maximum suppression when merging tiled
                object detections. Defaults to the constructor's
                ``nms_iou_threshold``.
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
                pil_image = Image.open(BytesIO(resp.content)).convert("RGB")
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
                nms_iou_threshold=nms_iou_threshold,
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

        nodata_mask = (
            metadata.get("nodata_mask") if isinstance(metadata, dict) else None
        )
        input_tensor = self._prepare_input(data, nodata_mask=nodata_mask)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})

        result = self._process_outputs(
            outputs,
            (original_h, original_w),
            threshold,
            return_probabilities,
            box_threshold=box_threshold,
            model_input_size=(int(input_tensor.shape[2]), int(input_tensor.shape[3])),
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
        nms_iou_threshold: Optional[float] = None,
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

        src_nodata_mask = (
            metadata.get("nodata_mask") if isinstance(metadata, dict) else None
        )

        def _slice_tile_meta(
            y0: int, y1: int, x0: int, x1: int
        ) -> Optional[Dict[str, Any]]:
            if src_nodata_mask is None:
                return None
            if src_nodata_mask.ndim == 3:
                return {"nodata_mask": src_nodata_mask[:, y0:y1, x0:x1]}
            return {"nodata_mask": src_nodata_mask[y0:y1, x0:x1]}

        if self.task == "object-detection":
            effective_nms_iou = (
                float(nms_iou_threshold)
                if nms_iou_threshold is not None
                else float(getattr(self, "nms_iou_threshold", 0.5))
            )
            if not np.isfinite(effective_nms_iou) or not (
                0.0 <= effective_nms_iou <= 1.0
            ):
                raise ValueError(
                    "nms_iou_threshold must be a finite number in [0.0, 1.0], "
                    f"got {effective_nms_iou!r}."
                )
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
                            _slice_tile_meta(y_start, y_end, x_start, x_end),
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
                    order = rest[iou <= effective_nms_iou]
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
                            _slice_tile_meta(y_start, y_end, x_start, x_end),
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
        model_input_size: Optional[Tuple[int, int]] = None,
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
                has_bg = meta.get("has_background_class")
                num_labels = meta.get("num_labels")
                if has_bg is True:
                    use_softmax_bg = True
                elif has_bg is False:
                    use_softmax_bg = False
                else:
                    use_softmax_bg = (
                        num_labels is not None
                        and logits_2d.shape[-1] == int(num_labels) + 1
                    )
                if use_softmax_bg:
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

                # Convert box coordinates according to explicit box_format metadata
                # when present; otherwise fall back to normalized cxcywh heuristic.
                raw_box_fmt = meta.get("box_format")
                box_fmt = str(raw_box_fmt).lower() if raw_box_fmt is not None else None
                if boxes.size > 0:
                    if box_fmt == "xyxy_px":
                        in_h = (
                            model_input_size[0]
                            if model_input_size is not None
                            else (getattr(self, "_model_height", None) or oh)
                        )
                        in_w = (
                            model_input_size[1]
                            if model_input_size is not None
                            else (getattr(self, "_model_width", None) or ow)
                        )
                        scale_x = float(ow) / float(in_w) if in_w else 1.0
                        scale_y = float(oh) / float(in_h) if in_h else 1.0
                        boxes = np.stack(
                            [
                                np.clip(boxes[:, 0] * scale_x, 0.0, float(ow)),
                                np.clip(boxes[:, 1] * scale_y, 0.0, float(oh)),
                                np.clip(boxes[:, 2] * scale_x, 0.0, float(ow)),
                                np.clip(boxes[:, 3] * scale_y, 0.0, float(oh)),
                            ],
                            axis=-1,
                        )
                    elif box_fmt == "xyxy_norm":
                        boxes = np.stack(
                            [
                                np.clip(boxes[:, 0] * ow, 0.0, float(ow)),
                                np.clip(boxes[:, 1] * oh, 0.0, float(oh)),
                                np.clip(boxes[:, 2] * ow, 0.0, float(ow)),
                                np.clip(boxes[:, 3] * oh, 0.0, float(oh)),
                            ],
                            axis=-1,
                        )
                    elif box_fmt == "cxcywh_norm" or (
                        box_fmt is None and float(np.max(np.abs(boxes))) <= 1.5
                    ):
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
                    pixel_area = poly.area / abs(transform.determinant)
                    if pixel_area < min_object_area:
                        continue
                    if max_object_area and pixel_area > max_object_area:
                        continue
                    if simplify_tolerance > 0:
                        # Side of a square with one pixel's area, in CRS units.
                        # Unlike transform.a, this stays correct for rotated rasters.
                        pixel_size = float(np.sqrt(abs(transform.determinant)))
                        poly = poly.simplify(
                            simplify_tolerance * pixel_size,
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
        if profile.get("driver") != "GTiff":
            # Same as _torch_io._use_geotiff_driver, but works without PyTorch
            profile["driver"] = "GTiff"
            for key in (
                "blockxsize",
                "blockysize",
                "tiled",
                "compress",
                "interleave",
                "photometric",
            ):
                profile.pop(key, None)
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
