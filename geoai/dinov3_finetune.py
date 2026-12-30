"""Module for finetuning DINOv3 for semantic segmentation of geospatial imagery.

This module provides a DPT (Dense Prediction Transformer) decoder on top of a
frozen DINOv3 backbone with optional LoRA adaptation.  It follows the same
PyTorch Lightning conventions used elsewhere in geoai (see ``timm_segment.py``).

Key components:

* :class:`DPTSegmentationHead` -- lightweight multi-scale decoder.
* :class:`LoRALinear` -- low-rank adaptation applied to ViT attention layers.
* :class:`DINOv3Segmenter` -- Lightning module that wires backbone + decoder.
* :class:`DINOv3SegmentationDataset` -- dataset for image/mask pairs (GeoTIFF).
* :func:`train_dinov3_segmentation` -- end-to-end training entry point.
* :func:`dinov3_segment_geotiff` -- sliding-window inference on a GeoTIFF.
"""

import logging
import math
import os
import pickle
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "DINOv3Segmenter",
    "DINOv3SegmentationDataset",
    "train_dinov3_segmentation",
    "dinov3_segment_geotiff",
]

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    LIGHTNING_AVAILABLE = True
except ImportError:
    pl = None  # type: ignore[assignment]
    LIGHTNING_AVAILABLE = False

# Resolve the base class for DINOv3Segmenter at import time so the
# class definition never fails even when Lightning is absent.
_LightningBase: type = pl.LightningModule if LIGHTNING_AVAILABLE else nn.Module  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model architecture helpers
# ---------------------------------------------------------------------------

# Layer indices for extracting multi-scale features from DINOv3 ViTs.
# Keyed by number of transformer blocks.
_EXTRACTION_LAYERS: Dict[int, List[int]] = {
    12: [2, 5, 8, 11],  # ViT-S, ViT-B
    24: [5, 11, 17, 23],  # ViT-L
    32: [7, 15, 23, 31],  # ViT-H / 7B
    40: [9, 19, 29, 39],  # ViT-g
}


def _get_extraction_layers(num_blocks: int) -> List[int]:
    """Return the intermediate layer indices for a given ViT depth.

    Args:
        num_blocks: Total number of transformer blocks in the backbone.

    Returns:
        List of four layer indices (0-indexed) used for multi-scale feature
        extraction.

    Raises:
        ValueError: If *num_blocks* is not in the supported set.
    """
    if num_blocks in _EXTRACTION_LAYERS:
        return _EXTRACTION_LAYERS[num_blocks]
    raise ValueError(
        f"Unsupported number of transformer blocks: {num_blocks}. "
        f"Supported values: {sorted(_EXTRACTION_LAYERS.keys())}."
    )


class LoRALinear(nn.Module):
    """Low-Rank Adaptation layer applied to an existing ``nn.Linear``.

    Only the low-rank matrices A and B are trainable; the original weight
    is kept frozen.  During ``forward``, the output is::

        out = original_linear(x) + (x @ A^T @ B^T) * (alpha / rank)

    Args:
        original: The ``nn.Linear`` layer to adapt.
        rank: Rank of the low-rank decomposition.
        alpha: Scaling factor (defaults to *rank*).
    """

    def __init__(
        self,
        original: nn.Linear,
        rank: int = 4,
        alpha: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.original = original
        self.rank = rank
        self.alpha = alpha if alpha is not None else float(rank)

        self.in_features = in_features = original.in_features
        self.out_features = out_features = original.out_features

        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Freeze the original weight.
        for p in self.original.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.original(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base_out + lora_out * (self.alpha / self.rank)


def _apply_lora_to_backbone(
    backbone: nn.Module,
    rank: int = 4,
    alpha: Optional[float] = None,
    target_modules: Tuple[str, ...] = ("qkv",),
) -> None:
    """Replace targeted ``nn.Linear`` modules with :class:`LoRALinear` in-place.

    Args:
        backbone: The ViT backbone to modify.
        rank: LoRA rank.
        alpha: LoRA scaling factor.
        target_modules: Tuple of substrings identifying which ``nn.Linear``
            modules to replace.  Only leaves whose name ends with one of
            these strings are adapted.
    """
    for name, module in list(backbone.named_modules()):
        for target in target_modules:
            if name.endswith(target) and isinstance(module, nn.Linear):
                parts = name.split(".")
                parent = backbone
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], LoRALinear(module, rank, alpha))


class DPTSegmentationHead(nn.Module):
    """Dense Prediction Transformer head for per-pixel segmentation.

    Extracts features at four intermediate depths from a ViT backbone,
    projects each to a common channel dimension, progressively fuses them
    with bilinear upsampling, and produces per-pixel class logits.

    Args:
        embed_dim: Hidden dimension of the backbone.
        num_classes: Number of output segmentation classes.
        features: Internal feature dimension used throughout the decoder.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        features: int = 256,
    ) -> None:
        super().__init__()
        # Project each backbone layer to *features* channels.
        self.projects = nn.ModuleList(
            [nn.Conv2d(embed_dim, features, kernel_size=1) for _ in range(4)]
        )
        # Refine each projected feature map.
        self.refine = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(features, features, kernel_size=3, padding=1),
                    nn.BatchNorm2d(features),
                    nn.GELU(),
                )
                for _ in range(4)
            ]
        )
        # Fuse all four scales.
        self.fuse = nn.Sequential(
            nn.Conv2d(features * 4, features, kernel_size=1),
            nn.BatchNorm2d(features),
            nn.GELU(),
        )
        self.head = nn.Conv2d(features, num_classes, kernel_size=1)

    def forward(
        self, multi_scale_features: List[torch.Tensor], target_size: Tuple[int, int]
    ) -> torch.Tensor:
        """Produce logits from multi-scale ViT features.

        Args:
            multi_scale_features: Four tensors of shape ``(B, C, H_p, W_p)``
                from the backbone intermediate layers.
            target_size: ``(H, W)`` of the input image -- logits are
                interpolated to this resolution.

        Returns:
            Tensor of shape ``(B, num_classes, H, W)``.
        """
        refined = []
        for feat, proj, ref in zip(multi_scale_features, self.projects, self.refine):
            refined.append(ref(proj(feat)))

        # Upsample all to the spatial size of the largest (first) feature map.
        target_h, target_w = refined[0].shape[2], refined[0].shape[3]
        upsampled = [refined[0]]
        for r in refined[1:]:
            upsampled.append(
                F.interpolate(
                    r, size=(target_h, target_w), mode="bilinear", align_corners=False
                )
            )

        fused = self.fuse(torch.cat(upsampled, dim=1))
        logits = self.head(fused)
        # Final interpolation to input resolution.
        logits = F.interpolate(
            logits, size=target_size, mode="bilinear", align_corners=False
        )
        return logits


# ---------------------------------------------------------------------------
# Lightning module
# ---------------------------------------------------------------------------


_VALID_INPUT_SCALING = ("dtype", "legacy")


def _load_torch_checkpoint_safe(checkpoint_path: str, map_location: Any = "cpu") -> Any:
    """Load a PyTorch checkpoint with ``weights_only=True`` and a clear error on failure."""
    try:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        raise RuntimeError(
            f"Failed to load checkpoint '{checkpoint_path}' with weights_only=True. "
            "GeoAI enforces weights_only=True by default for security. If this is a "
            "trusted legacy checkpoint containing pickled Python objects, re-save it "
            "as a plain state_dict (torch.save(model.state_dict(), path)) or register "
            "trusted globals with torch.serialization.add_safe_globals()."
        ) from exc


def _unwrap_state_dict(state: Any) -> Tuple[Any, Optional[str]]:
    """Extract state_dict and optional input_scaling policy from a loaded checkpoint."""
    if isinstance(state, dict):
        policy = state.get("input_scaling", state.get("preprocessing_policy"))
        if "state_dict" in state and isinstance(state["state_dict"], dict):
            return state["state_dict"], policy
        if "model_state_dict" in state and isinstance(state["model_state_dict"], dict):
            return state["model_state_dict"], policy
        return state, policy
    return state, None


def _normalize_dinov3_array(
    img: np.ndarray,
    src_dtype: np.dtype,
    input_scaling: str = "dtype",
    float_scale: Optional[float] = None,
) -> np.ndarray:
    """Normalize a ``(C, H, W)`` float32 raster array according to *input_scaling*.

    Args:
        img: Float32 image array of shape ``(C, H, W)``.
        src_dtype: Original raster dtype before casting to float32.
        input_scaling: ``"dtype"`` for dtype-aware scaling (consistent across
            training and inference) or ``"legacy"`` for the historical ``/ 255.0``
            behavior used by checkpoints trained before dtype-aware scaling.
        float_scale: Optional raster-wide divisor for floating-point rasters
            under ``"dtype"`` scaling. When ``None``, uses the array maximum
            (single-image training path).
    """
    if input_scaling not in _VALID_INPUT_SCALING:
        raise ValueError(
            f"Invalid input_scaling '{input_scaling}'. "
            f"Expected one of {_VALID_INPUT_SCALING}."
        )

    if input_scaling == "legacy":
        img_max = float(img.max()) if img.size > 0 else 0.0
        if img_max > 1.0:
            img = img / 255.0
        return img

    if src_dtype == np.uint8:
        return img / 255.0
    if src_dtype == np.uint16:
        return img / 65535.0
    if np.issubdtype(src_dtype, np.integer):
        dtype_max = float(np.iinfo(src_dtype).max)
        return np.clip(img, 0.0, dtype_max) / dtype_max

    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    scale = float_scale
    if scale is None:
        img_max = float(img.max()) if img.size > 0 else 0.0
        if img_max > 1.0:
            scale = 255.0 if img_max <= 255.0 else img_max
        else:
            scale = 1.0
    if scale > 1.0:
        img = img / scale
    return np.clip(img, 0.0, 1.0)


def _compute_raster_float_scale(src: Any, num_channels: int) -> float:
    """Compute a single raster-wide finite scale factor for floating-point imagery."""
    bands = list(range(1, min(src.count, num_channels) + 1))
    raster_max = 0.0
    block_windows = None
    if hasattr(src, "block_windows"):
        try:
            block_windows = list(src.block_windows(1))
        except Exception:
            block_windows = None

    if block_windows:
        for _, win in block_windows:
            arr = src.read(bands, window=win).astype(np.float32)
            finite = arr[np.isfinite(arr)]
            if finite.size > 0:
                val = float(finite.max())
                if val > raster_max:
                    raster_max = val
    else:
        arr = src.read(bands).astype(np.float32)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            raster_max = float(finite.max())

    if raster_max <= 1.0:
        return 1.0
    if raster_max <= 255.0:
        return 255.0
    return raster_max


class DINOv3Segmenter(_LightningBase):
    """PyTorch Lightning module for DINOv3-based semantic segmentation.

    The backbone is loaded from ``torch.hub`` (or a local clone) and is
    **frozen** by default.  Optional LoRA adaptation can be enabled to
    cheaply adapt the backbone while keeping memory usage low.  The DPT
    decoder is always trainable.

    Args:
        model_name: DINOv3 hub model identifier (e.g. ``"dinov3_vitl16"``).
        weights_path: Path to pretrained backbone weights.  When ``None``
            the SAT-493M checkpoint is downloaded from Hugging Face.
        num_classes: Number of segmentation classes (>= 2).
        decoder_features: Hidden dimension of the DPT decoder.
        learning_rate: Peak learning rate for AdamW.
        weight_decay: Weight decay for AdamW.
        freeze_backbone: Whether to freeze all backbone parameters.
        use_lora: Apply LoRA adaptation to the backbone attention layers.
        lora_rank: Rank of the LoRA decomposition.
        lora_alpha: LoRA scaling factor (defaults to *lora_rank*).
        loss_fn: Custom loss function.  Defaults to ``CrossEntropyLoss``.
        class_weights: Optional per-class weights for the loss.
        ignore_index: Label index to ignore in the loss (e.g. 255 for nodata).
        num_channels: Number of input channels to feed to the backbone (default
            3). Image batches with more bands are truncated to this count.
        normalize_input: When ``True`` (default), integer-dtype image batches
            are divided by 255 inside ``_unpack_batch``. Float batches are
            assumed to be already model-ready and are passed through unchanged.
    """

    def __init__(
        self,
        model_name: str = "dinov3_vitl16",
        weights_path: Optional[str] = None,
        num_classes: int = 2,
        decoder_features: int = 256,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        freeze_backbone: bool = True,
        use_lora: bool = False,
        lora_rank: int = 4,
        lora_alpha: Optional[float] = None,
        loss_fn: Optional[nn.Module] = None,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = 255,
        num_channels: int = 3,
        normalize_input: bool = True,
        input_scaling: str = "dtype",
    ) -> None:
        if not LIGHTNING_AVAILABLE:
            raise ImportError(
                "PyTorch Lightning is required. Install it with: pip install lightning"
            )
        if input_scaling not in _VALID_INPUT_SCALING:
            raise ValueError(
                f"Invalid input_scaling '{input_scaling}'. "
                f"Expected one of {_VALID_INPUT_SCALING}."
            )
        super().__init__()
        self.save_hyperparameters(ignore=["loss_fn"])

        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        from .timm_segment import _PooledIoU

        self.val_iou = _PooledIoU(num_classes, ignore_index)
        self.test_iou = _PooledIoU(num_classes, ignore_index)

        # --- backbone ---
        self.backbone = self._load_backbone(model_name, weights_path)
        self.patch_size: int = self.backbone.patch_size
        self.embed_dim: int = self.backbone.embed_dim
        num_blocks = len(self.backbone.blocks)
        self.extraction_layers = _get_extraction_layers(num_blocks)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        if use_lora:
            _apply_lora_to_backbone(self.backbone, rank=lora_rank, alpha=lora_alpha)

        # --- decoder ---
        self.decoder = DPTSegmentationHead(
            embed_dim=self.embed_dim,
            num_classes=num_classes,
            features=decoder_features,
        )

        # --- loss ---
        if loss_fn is not None:
            self.loss_fn = loss_fn
        elif class_weights is not None:
            self.loss_fn = nn.CrossEntropyLoss(
                weight=class_weights, ignore_index=ignore_index
            )
        else:
            self.loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_channels = num_channels
        self.normalize_input = normalize_input
        self.input_scaling = input_scaling

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Preserve legacy input scaling when loading checkpoints saved without a policy."""
        hparams = checkpoint.get("hyper_parameters", {})
        if isinstance(hparams, dict) and "input_scaling" not in hparams:
            self.input_scaling = "legacy"

    # -- backbone loading (mirrors DINOv3GeoProcessor) --

    @staticmethod
    def _load_backbone(
        model_name: str,
        weights_path: Optional[str],
    ) -> nn.Module:
        """Load and return a DINOv3 ViT backbone.

        When *weights_path* is ``None`` the SAT-493M checkpoint is
        downloaded from Hugging Face via ``huggingface_hub``.
        """
        from huggingface_hub import hf_hub_download

        dinov3_location = os.getenv("DINOV3_LOCATION", "facebookresearch/dinov3")
        source = "local" if dinov3_location != "facebookresearch/dinov3" else "github"

        if (
            dinov3_location != "facebookresearch/dinov3"
            and dinov3_location not in sys.path
        ):
            sys.path.append(dinov3_location)

        model = torch.hub.load(
            repo_or_dir=dinov3_location,
            model=model_name,
            source=source,
            pretrained=False,
            weights=None,
            trust_repo=True,
            skip_validation=True,
        )

        if weights_path and os.path.exists(weights_path):
            raw_state = _load_torch_checkpoint_safe(weights_path, map_location="cpu")
            state_dict, _ = _unwrap_state_dict(raw_state)
        else:
            if weights_path:
                logger.warning(
                    "weights_path '%s' not found; downloading SAT-493M defaults",
                    weights_path,
                )
            weights_file = hf_hub_download(
                repo_id="giswqs/geoai", filename="dinov3_vitl16_sat493m.pth"
            )
            raw_state = _load_torch_checkpoint_safe(weights_file, map_location="cpu")
            state_dict, _ = _unwrap_state_dict(raw_state)

        model.load_state_dict(state_dict, strict=False)
        return model

    # -- forward / steps --

    def _extract_multi_scale(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return four intermediate feature maps from the backbone.

        Each tensor has shape ``(B, embed_dim, H_p, W_p)`` where
        ``H_p = H / patch_size`` and ``W_p = W / patch_size``.

        We pass the explicit list of layer indices (e.g. ``[2, 5, 8, 11]``)
        rather than an integer ``n`` so we extract features at evenly-spaced
        depths instead of only from the last ``n`` blocks.
        """
        features = self.backbone.get_intermediate_layers(
            x, n=self.extraction_layers, reshape=True, norm=True
        )
        return list(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Produce per-pixel class logits.

        Args:
            x: Input tensor of shape ``(B, 3, H, W)`` where ``H`` and ``W``
               are divisible by *patch_size*.

        Returns:
            Logits of shape ``(B, num_classes, H, W)``.
        """
        target_size = (x.shape[2], x.shape[3])
        multi_scale = self._extract_multi_scale(x)
        return self.decoder(multi_scale, target_size)

    def _unpack_batch(
        self, batch: Any, require_target: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Convert tuple or TorchGeo dict batches to tensors for DINOv3."""
        from .utils.sampling import geo_sample_to_tuple

        target_key = "mask"
        if not require_target and isinstance(batch, dict) and target_key not in batch:
            target_key = None
        x, y = geo_sample_to_tuple(
            batch,
            target_key=target_key,
            num_channels=self.num_channels,
            normalize=self.normalize_input,
            squeeze_target=True,
        )
        if require_target and y is None:
            raise ValueError("DINOv3 segmentation batches must include a target mask")
        return x, y

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, y = self._unpack_batch(batch)
        assert y is not None
        logits = self(x)
        loss = self.loss_fn(logits, y)
        pred = torch.argmax(logits, dim=1)
        iou = self._compute_miou(pred, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_iou", iou, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, y = self._unpack_batch(batch)
        assert y is not None
        logits = self(x)
        loss = self.loss_fn(logits, y)
        pred = torch.argmax(logits, dim=1)
        self.val_iou.update(pred, y)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_iou", self.val_iou, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, y = self._unpack_batch(batch)
        assert y is not None
        logits = self(x)
        loss = self.loss_fn(logits, y)
        pred = torch.argmax(logits, dim=1)
        self.test_iou.update(pred, y)
        self.log("test_loss", loss, on_epoch=True)
        self.log("test_iou", self.test_iou, on_step=False, on_epoch=True)
        return loss

    def _compute_miou(
        self, pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6
    ) -> torch.Tensor:
        """Compute mean Intersection over Union across all classes."""
        num_classes = self.hparams.num_classes
        ignore_index = self.hparams.ignore_index
        ious: List[torch.Tensor] = []
        for cls in range(num_classes):
            if cls == ignore_index:
                continue
            pred_cls = pred == cls
            target_cls = target == cls
            # Exclude ignored pixels from the computation.
            valid = target != ignore_index
            pred_cls = pred_cls & valid
            target_cls = target_cls & valid
            intersection = (pred_cls & target_cls).float().sum()
            union = (pred_cls | target_cls).float().sum()
            if union == 0:
                continue
            ious.append((intersection + smooth) / (union + smooth))
        if not ious:
            return torch.tensor(0.0, device=pred.device)
        return torch.stack(ious).mean()

    def configure_optimizers(self) -> Dict[str, Any]:
        # Only pass parameters that require grad.
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=self.learning_rate, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs, eta_min=self.learning_rate * 0.01
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }

    def predict_step(self, batch: Any, batch_idx: int) -> Dict[str, torch.Tensor]:
        x, _ = self._unpack_batch(batch, require_target=False)
        logits = self(x)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        return {"predictions": preds, "probabilities": probs}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class DINOv3SegmentationDataset(Dataset):
    """Dataset for image/mask pairs stored as GeoTIFF files.

    Images are read with ``rasterio``, selecting the first three bands if
    more are available, and normalised to ``[0, 1]``.  Masks are single-band
    integer arrays.

    Args:
        image_paths: List of paths to image GeoTIFF files.
        mask_paths: List of paths to mask GeoTIFF files.
        patch_size: ViT patch size -- spatial dimensions are padded to a
            multiple of this value.
        target_size: If given, images and masks are resized to
            ``(target_size, target_size)`` before patching.
        num_channels: Number of image channels to use.
        transform: Optional callable ``(image, mask) -> (image, mask)``
            applied after loading and normalising.
    """

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        patch_size: int = 16,
        target_size: Optional[int] = None,
        num_channels: int = 3,
        transform: Optional[Any] = None,
        input_scaling: str = "dtype",
    ) -> None:
        if len(image_paths) != len(mask_paths):
            raise ValueError(
                f"Number of images ({len(image_paths)}) does not match "
                f"number of masks ({len(mask_paths)})"
            )
        if len(image_paths) == 0:
            raise ValueError("image_paths must not be empty")
        if input_scaling not in _VALID_INPUT_SCALING:
            raise ValueError(
                f"Invalid input_scaling '{input_scaling}'. "
                f"Expected one of {_VALID_INPUT_SCALING}."
            )

        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.patch_size = patch_size
        self.target_size = target_size
        self.num_channels = num_channels
        self.transform = transform
        self.input_scaling = input_scaling

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        import rasterio

        # --- image ---
        with rasterio.open(self.image_paths[idx]) as src:
            raw_dtypes = getattr(src, "dtypes", None)
            src_dtype = np.dtype(raw_dtypes[0]) if raw_dtypes else np.dtype("float32")
            image = src.read().astype(np.float32)  # (C, H, W)

        # Channel selection / padding.
        if image.shape[0] == 1 and self.num_channels > 1:
            image = np.repeat(image, self.num_channels, axis=0)
        elif image.shape[0] > self.num_channels:
            image = image[: self.num_channels]
        elif image.shape[0] < self.num_channels:
            pad = np.zeros(
                (self.num_channels, image.shape[1], image.shape[2]), dtype=np.float32
            )
            pad[: image.shape[0]] = image
            image = pad

        # Normalise according to the configured scaling policy.
        image = _normalize_dinov3_array(
            image, src_dtype, input_scaling=self.input_scaling
        )

        # --- mask ---
        with rasterio.open(self.mask_paths[idx]) as src:
            mask = src.read(1).astype(np.int64)  # (H, W)

        # Optional resize.
        if self.target_size is not None:
            from PIL import Image as PILImage

            # Resize image (C, H, W) -> (C, target_size, target_size).
            img_pil = PILImage.fromarray(
                (np.clip(np.transpose(image, (1, 2, 0)), 0.0, 1.0) * 255).astype(
                    np.uint8
                )
            )
            img_pil = img_pil.resize(
                (self.target_size, self.target_size), PILImage.BILINEAR
            )
            image = np.transpose(
                np.array(img_pil).astype(np.float32) / 255.0, (2, 0, 1)
            )

            mask_pil = PILImage.fromarray(mask.astype(np.uint8))
            mask_pil = mask_pil.resize(
                (self.target_size, self.target_size), PILImage.NEAREST
            )
            mask = np.array(mask_pil).astype(np.int64)

        # Pad to multiple of patch_size.
        _, h, w = image.shape
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            image = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
            mask = np.pad(
                mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=255
            )

        image = torch.from_numpy(image)
        mask = torch.from_numpy(mask)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return image, mask


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------


def train_dinov3_segmentation(
    train_dataset: Optional[Dataset] = None,
    val_dataset: Optional[Dataset] = None,
    test_dataset: Optional[Dataset] = None,
    train_dataloader: Any = None,
    val_dataloader: Any = None,
    test_dataloader: Any = None,
    model_name: str = "dinov3_vitl16",
    weights_path: Optional[str] = None,
    num_classes: int = 2,
    decoder_features: int = 256,
    output_dir: str = "output",
    batch_size: int = 4,
    num_epochs: int = 50,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    num_workers: int = 4,
    freeze_backbone: bool = True,
    use_lora: bool = False,
    lora_rank: int = 4,
    lora_alpha: Optional[float] = None,
    class_weights: Optional[List[float]] = None,
    loss_fn: Optional[nn.Module] = None,
    ignore_index: int = 255,
    accelerator: str = "auto",
    devices: str = "auto",
    monitor_metric: str = "val_loss",
    mode: str = "min",
    patience: int = 10,
    save_top_k: int = 1,
    checkpoint_path: Optional[str] = None,
    num_channels: int = 3,
    normalize_input: bool = True,
    input_scaling: str = "dtype",
    **kwargs: Any,
) -> "DINOv3Segmenter":
    """Train a DINOv3-based semantic segmentation model.

    This is the main entry point for finetuning.  It creates a
    :class:`DINOv3Segmenter`, sets up data loaders, callbacks, and a
    Lightning trainer, then runs ``trainer.fit()``.

    Args:
        train_dataset: Training dataset returning ``(image, mask)`` tuples.
        val_dataset: Optional validation dataset.
        test_dataset: Optional test dataset.
        train_dataloader: Optional prebuilt training dataloader. This can be a
            TorchGeo dataloader returning sample dictionaries.
        val_dataloader: Optional prebuilt validation dataloader.
        test_dataloader: Optional prebuilt test dataloader.
        model_name: DINOv3 model name (``"dinov3_vitl16"``, etc.).
        weights_path: Optional path to pretrained backbone weights.
        num_classes: Number of segmentation classes.
        decoder_features: Hidden dim of the DPT decoder.
        output_dir: Directory for checkpoints and logs.
        batch_size: Training batch size.
        num_epochs: Maximum training epochs.
        learning_rate: Peak learning rate.
        weight_decay: AdamW weight decay.
        num_workers: DataLoader workers.
        freeze_backbone: Freeze backbone parameters.
        use_lora: Apply LoRA to backbone attention layers.
        lora_rank: LoRA rank.
        lora_alpha: LoRA scaling factor.
        class_weights: Per-class loss weights. Ignored when *loss_fn* is
            provided.
        loss_fn: Custom loss function. Overrides *class_weights* and
            *ignore_index* when provided. You can pass any PyTorch loss
            module, including ``DiceLoss``, ``TverskyLoss``, or
            ``UnifiedFocalLoss`` from ``geoai.landcover_train``.
        ignore_index: Label value to ignore in loss (default 255). Ignored
            when *loss_fn* is provided.
        accelerator: Lightning accelerator.
        devices: Lightning devices.
        monitor_metric: Metric to monitor for checkpointing.
        mode: ``"min"`` or ``"max"`` for the monitored metric.
        patience: Early-stopping patience.
        save_top_k: Number of best checkpoints to keep.
        checkpoint_path: Path to resume training from.
        num_channels: Number of image channels expected by the backbone. Image
            batches with more bands are truncated to this count.
        normalize_input: When ``True`` (default), integer image batches are
            divided by 255. Float batches are assumed to be model-ready.
        **kwargs: Extra arguments forwarded to ``pl.Trainer``. These
            override the defaults set here; ``callbacks`` are added to the
            built-in checkpoint and early-stopping callbacks.

    Returns:
        The trained :class:`DINOv3Segmenter` model.
    """
    if not LIGHTNING_AVAILABLE:
        raise ImportError(
            "PyTorch Lightning is required. Install it with: pip install lightning"
        )

    output_dir = os.path.abspath(output_dir)
    parent_dir = os.path.dirname(output_dir)
    if parent_dir and not os.path.isdir(parent_dir):
        raise FileNotFoundError(
            f"Parent directory of output_dir does not exist: {parent_dir}"
        )

    os.makedirs(output_dir, exist_ok=True)
    model_dir = os.path.join(output_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    if train_dataloader is None and train_dataset is None:
        raise ValueError("Provide either train_dataset or train_dataloader")

    weight_tensor = None
    if class_weights is not None:
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32)

    model = DINOv3Segmenter(
        model_name=model_name,
        weights_path=weights_path,
        num_classes=num_classes,
        decoder_features=decoder_features,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        freeze_backbone=freeze_backbone,
        use_lora=use_lora,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        loss_fn=loss_fn,
        class_weights=weight_tensor,
        ignore_index=ignore_index,
        num_channels=num_channels,
        normalize_input=normalize_input,
        input_scaling=input_scaling,
    )

    if train_dataloader is None:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = train_dataloader

    val_loader = val_dataloader
    if val_loader is None and val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

    callbacks = []
    checkpoint_callback = ModelCheckpoint(
        dirpath=model_dir,
        filename=f"dinov3_seg_{{epoch:02d}}_{{val_loss:.4f}}",
        monitor=monitor_metric,
        mode=mode,
        save_top_k=save_top_k,
        save_last=True,
        verbose=True,
    )
    callbacks.append(checkpoint_callback)

    early_stop = EarlyStopping(
        monitor=monitor_metric,
        patience=patience,
        mode=mode,
        verbose=True,
    )
    callbacks.append(early_stop)

    csv_logger = CSVLogger(model_dir, name="lightning_logs")

    # User kwargs override the defaults and user callbacks are added to ours.
    extra_callbacks = kwargs.pop("callbacks", None) or []
    if not isinstance(extra_callbacks, (list, tuple)):
        extra_callbacks = [extra_callbacks]
    trainer_kwargs = {
        "max_epochs": num_epochs,
        "accelerator": accelerator,
        "devices": devices,
        "logger": csv_logger,
        "log_every_n_steps": 10,
        **kwargs,
    }
    trainer = pl.Trainer(callbacks=callbacks + list(extra_callbacks), **trainer_kwargs)

    logger.info(
        "Training DINOv3 segmentation for %s epochs...", trainer_kwargs["max_epochs"]
    )
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=checkpoint_path,
    )

    test_loader = test_dataloader
    if test_loader is None and test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

    if test_loader is not None:
        logger.info("Testing model on test set...")
        trainer.test(model, dataloaders=test_loader)

    logger.info("Best model saved at: %s", checkpoint_callback.best_model_path)
    return model


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------


def dinov3_segment_geotiff(
    input_path: str,
    output_path: str,
    checkpoint_path: str,
    model_name: str = "dinov3_vitl16",
    weights_path: Optional[str] = None,
    num_classes: int = 2,
    decoder_features: int = 256,
    window_size: int = 512,
    overlap: int = 256,
    batch_size: int = 4,
    device: Optional[str] = None,
    quiet: bool = False,
    input_scaling: Optional[str] = None,
    input_scale: Optional[float] = None,
    use_lora: bool = False,
    lora_rank: Optional[int] = None,
    lora_alpha: Optional[float] = None,
) -> None:
    """Run sliding-window segmentation inference on a GeoTIFF.

    The nodata value of the input is kept in the mask unless a pixel is
    predicted as that value, which would hide it (for example class 0 when
    the input nodata is 0). In that case the mask has no nodata value.

    Args:
        input_path: Path to input GeoTIFF.
        output_path: Path for the output segmentation mask GeoTIFF.
        checkpoint_path: Path to a Lightning ``.ckpt`` or plain ``.pth``
            file containing the trained :class:`DINOv3Segmenter`.
        model_name: DINOv3 model name used during training.
        weights_path: Backbone weights path (only needed for ``.pth`` files).
        num_classes: Number of segmentation classes used during training.
        decoder_features: Decoder hidden dim used during training.
        window_size: Spatial size of the sliding window (pixels).
        overlap: Overlap between adjacent windows (pixels).
        batch_size: Number of windows to process at once.
        device: Device string (auto-detected if ``None``).
        quiet: Suppress progress output.
        input_scaling: Optional preprocessing policy override (``"dtype"`` or
            ``"legacy"``). When ``None``, uses the policy stored in the
            checkpoint and defaults to ``"legacy"`` for older checkpoints that
            predate policy metadata.
        input_scale: Optional fixed divisor for floating-point rasters under
            ``"dtype"`` scaling. When ``None``, a single raster-wide scale is
            computed once before the sliding-window loop so overlapping windows
            share an identical scale.
    """
    import rasterio
    from rasterio.windows import Window
    from ._raster_profile import _contains_nodata
    from .progress import tqdm

    if overlap >= window_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than window_size ({window_size})"
        )
    if input_scaling is not None and input_scaling not in _VALID_INPUT_SCALING:
        raise ValueError(
            f"Invalid input_scaling '{input_scaling}'. "
            f"Expected one of {_VALID_INPUT_SCALING}."
        )
    if input_scale is not None and input_scale <= 0:
        raise ValueError(f"input_scale must be positive, got {input_scale}")

    if device is None:
        from .utils.device import get_device

        dev = get_device()
    else:
        dev = torch.device(device)

    # Load model and resolve checkpoint preprocessing policy.
    ckpt_scaling: Optional[str] = None
    if checkpoint_path.endswith(".ckpt"):
        model_module = DINOv3Segmenter.load_from_checkpoint(
            checkpoint_path, map_location=dev
        )
        ckpt_scaling = getattr(model_module, "input_scaling", None)
    else:
        raw_state = _load_torch_checkpoint_safe(checkpoint_path, map_location=dev)
        state, ckpt_scaling = _unwrap_state_dict(raw_state)
        lora_a_tensors = [
            v for k, v in state.items() if k.endswith(".lora_A") and hasattr(v, "shape")
        ]
        detected_lora = use_lora or bool(lora_a_tensors)
        resolved_lora_rank = lora_rank
        if resolved_lora_rank is None:
            if lora_a_tensors and len(lora_a_tensors[0].shape) >= 1:
                resolved_lora_rank = int(lora_a_tensors[0].shape[0])
            else:
                resolved_lora_rank = 4
        model_module = DINOv3Segmenter(
            model_name=model_name,
            weights_path=weights_path,
            num_classes=num_classes,
            decoder_features=decoder_features,
            use_lora=detected_lora,
            lora_rank=resolved_lora_rank,
            lora_alpha=lora_alpha,
        )
        model_module.load_state_dict(state, strict=False)

    effective_scaling = (
        input_scaling if input_scaling is not None else (ckpt_scaling or "legacy")
    )

    model_module.eval()
    model_module = model_module.to(dev)
    patch_size = model_module.patch_size

    with rasterio.open(input_path) as src:
        meta = src.meta.copy()
        height, width = src.shape
        raw_dtypes = getattr(src, "dtypes", None)
        if raw_dtypes:
            src_dtype = np.dtype(raw_dtypes[0])
        elif meta.get("dtype") is not None:
            src_dtype = np.dtype(meta["dtype"])
        else:
            src_dtype = np.dtype("float32")
        num_channels = 3

        float_scale: Optional[float] = None
        if effective_scaling == "dtype" and not np.issubdtype(src_dtype, np.integer):
            if input_scale is not None:
                float_scale = float(input_scale)
            else:
                float_scale = _compute_raster_float_scale(src, num_channels)

        stride = window_size - overlap
        n_rows = max(1, int(np.ceil((height - overlap) / stride)))
        n_cols = max(1, int(np.ceil((width - overlap) / stride)))

        if not quiet:
            logger.info(
                "Processing %d x %d = %d windows", n_rows, n_cols, n_rows * n_cols
            )

        # Precompute the padded tensor size so every window in a batch
        # has the same spatial dimensions.
        padded_h = window_size + (patch_size - window_size % patch_size) % patch_size
        padded_w = padded_h  # square

        row_starts = [min(i * stride, height - 1) for i in range(n_rows)]
        col_starts = [min(j * stride, width - 1) for j in range(n_cols)]

        def _write_boundaries(starts: List[int], size: int) -> List[int]:
            """Return output boundaries for non-overlapping window interiors.

            Args:
                starts: Window start offsets along one raster dimension.
                size: Full size of the raster dimension.

            Returns:
                Monotonic boundaries with one more element than ``starts``.
            """
            boundaries = [0]
            for idx in range(len(starts) - 1):
                left_end = min(starts[idx] + window_size, size)
                right_start = starts[idx + 1]
                overlap_size = max(0, left_end - right_start)
                boundaries.append(right_start + overlap_size // 2)
            boundaries.append(size)
            return boundaries

        row_boundaries = _write_boundaries(row_starts, height)
        col_boundaries = _write_boundaries(col_starts, width)

        def _prepare_window(img: np.ndarray) -> Tuple[np.ndarray, int, int]:
            """Normalise, channel-select, and pad a raw window."""
            if img.shape[0] > num_channels:
                img = img[:num_channels]
            elif img.shape[0] < num_channels:
                pad_arr = np.zeros(
                    (num_channels, img.shape[1], img.shape[2]), dtype=np.float32
                )
                pad_arr[: img.shape[0]] = img
                img = pad_arr

            img = _normalize_dinov3_array(
                img,
                src_dtype,
                input_scaling=effective_scaling,
                float_scale=float_scale,
            )

            h, w = img.shape[1], img.shape[2]
            if h < padded_h or w < padded_w:
                padded = np.zeros((num_channels, padded_h, padded_w), dtype=np.float32)
                padded[:, :h, :w] = img
                img = padded
            return img, h, w

        # The prediction is never held in full, so record whether it uses nodata
        nodata_predicted = False

        def _flush_batch(
            batch_imgs: List[np.ndarray],
            batch_meta: List[Tuple[int, int, int, int, int, int, int, int, int, int]],
            dst: Any,
        ) -> None:
            """Run inference on a batch and write each output window."""
            nonlocal nodata_predicted
            tensor = torch.from_numpy(np.stack(batch_imgs)).to(dev)
            logits = model_module(tensor)
            preds = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)

            for k, (rs, _re, cs, _ce, wrs, wre, wcs, wce, h, w) in enumerate(
                batch_meta
            ):
                local_rs = wrs - rs
                local_re = local_rs + (wre - wrs)
                local_cs = wcs - cs
                local_ce = local_cs + (wce - wcs)
                pred = preds[k, :h, :w]
                pred = pred[local_rs:local_re, local_cs:local_ce]
                out_window = Window(wcs, wrs, wce - wcs, wre - wrs)
                dst.write(pred, 1, window=out_window)
                nodata_predicted = nodata_predicted or _contains_nodata(
                    pred, meta.get("nodata")
                )

        meta.pop("photometric", None)
        if meta.get("nodata") is not None:
            try:
                nd_f = float(meta["nodata"])
            except (TypeError, ValueError):
                meta["nodata"] = None
            else:
                if not np.isfinite(nd_f) or nd_f < 0 or nd_f > 255 or nd_f != int(nd_f):
                    meta["nodata"] = None
        meta.update(
            {"driver": "GTiff", "count": 1, "dtype": "uint8", "compress": "lzw"}
        )
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with torch.no_grad():
            batch_imgs: List[np.ndarray] = []
            batch_meta: List[
                Tuple[int, int, int, int, int, int, int, int, int, int]
            ] = []

            total_windows = n_rows * n_cols
            pbar = tqdm(total=total_windows, disable=quiet, desc="Windows")

            with rasterio.open(output_path, "w", **meta) as dst:
                for i, row_start in enumerate(row_starts):
                    for j, col_start in enumerate(col_starts):
                        row_end = min(row_start + window_size, height)
                        col_end = min(col_start + window_size, width)
                        write_row_start = row_boundaries[i]
                        write_row_end = row_boundaries[i + 1]
                        write_col_start = col_boundaries[j]
                        write_col_end = col_boundaries[j + 1]

                        win = Window(
                            col_start,
                            row_start,
                            col_end - col_start,
                            row_end - row_start,
                        )
                        raw = src.read(window=win).astype(np.float32)
                        img, h, w = _prepare_window(raw)

                        batch_imgs.append(img)
                        batch_meta.append(
                            (
                                row_start,
                                row_end,
                                col_start,
                                col_end,
                                write_row_start,
                                write_row_end,
                                write_col_start,
                                write_col_end,
                                h,
                                w,
                            )
                        )

                        if len(batch_imgs) == batch_size:
                            _flush_batch(batch_imgs, batch_meta, dst)
                            pbar.update(len(batch_imgs))
                            batch_imgs.clear()
                            batch_meta.clear()

                # Flush remaining windows.
                if batch_imgs:
                    _flush_batch(batch_imgs, batch_meta, dst)
                    pbar.update(len(batch_imgs))

                if nodata_predicted:
                    dst.nodata = None

            pbar.close()

    if not quiet:
        logger.info("Segmentation saved to %s", output_path)
