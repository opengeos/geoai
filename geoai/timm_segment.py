"""Module for training semantic segmentation models using timm encoders with PyTorch Lightning."""

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from .progress import tqdm

try:
    import timm

    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

try:
    import segmentation_models_pytorch as smp

    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
    from lightning.pytorch.loggers import CSVLogger
    from torchmetrics import Metric

    LIGHTNING_AVAILABLE = True
except ImportError:
    LIGHTNING_AVAILABLE = False

_MetricBase = Metric if LIGHTNING_AVAILABLE else nn.Module
_LightningBase = pl.LightningModule if LIGHTNING_AVAILABLE else nn.Module
_ModelCheckpointBase = ModelCheckpoint if LIGHTNING_AVAILABLE else object


class _NormalizationModelCheckpoint(_ModelCheckpointBase):
    """Module-scope ModelCheckpoint subclass that publishes normalization.json."""

    def __init__(
        self,
        *args: Any,
        normalization_stats: Optional[Dict[str, Any]] = None,
        save_normalization: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._normalization_stats = normalization_stats
        self._save_normalization = bool(save_normalization)

    def _save_checkpoint(self, trainer: Any, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        from .utils.normalization import (
            NORMALIZATION_STATS_FILENAME,
            save_normalization_stats,
        )

        abs_ckpt = os.path.abspath(filepath)
        save_normalization_stats(
            {"normalization_stats": self._normalization_stats},
            f"{abs_ckpt}.normalization.json",
        )
        if self._normalization_stats is not None and self._save_normalization:
            ckpt_dir = os.path.dirname(abs_ckpt)
            save_normalization_stats(
                self._normalization_stats,
                os.path.join(ckpt_dir, NORMALIZATION_STATS_FILENAME),
            )


from geoai._raster_profile import _clear_predicted_nodata
from geoai._torch_io import _clear_incompatible_nodata, _safe_torch_load


class _PooledIoU(_MetricBase):
    """Mean IoU over all pixels seen since the last reset.

    Per-class intersections and unions are summed over batches (and over
    processes when training is distributed) before the IoU is taken, so the
    result does not depend on how the data is split into batches. As in
    ``TimmSegmentationModel._compute_iou``, a class that appears in neither
    the predictions nor the targets is left out of the mean.

    Pixels whose target equals ``ignore_index`` are dropped from both the
    predictions and the targets, so whatever the model predicts there is not
    counted. An ``ignore_index`` inside ``[0, num_classes)`` is also left out
    of the mean.
    """

    full_state_update = False

    def __init__(self, num_classes: int, ignore_index: Optional[int] = None):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        if hasattr(self, "add_state"):
            self.add_state(
                "intersection",
                default=torch.zeros(num_classes, dtype=torch.long),
                dist_reduce_fx="sum",
            )
            self.add_state(
                "union",
                default=torch.zeros(num_classes, dtype=torch.long),
                dist_reduce_fx="sum",
            )
        else:
            self.register_buffer(
                "intersection", torch.zeros(num_classes, dtype=torch.long)
            )
            self.register_buffer("union", torch.zeros(num_classes, dtype=torch.long))

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """Add one batch's per-class intersections and unions.

        Args:
            pred: Predicted class indices, any shape.
            target: Target class indices, same shape as ``pred``. Pixels
                equal to ``ignore_index`` are skipped. Other values outside
                ``[0, num_classes)`` count towards no class.
        """
        n = self.num_classes
        pred = pred.flatten().long()
        target = target.flatten().long()
        if self.ignore_index is not None:
            keep = target != self.ignore_index
            pred = pred[keep]
            target = target[keep]
        pred_ok = (pred >= 0) & (pred < n)
        target_ok = (target >= 0) & (target < n)
        inter = torch.bincount(target[(pred == target) & target_ok], minlength=n)
        pred_count = torch.bincount(pred[pred_ok], minlength=n)
        target_count = torch.bincount(target[target_ok], minlength=n)
        self.intersection += inter
        self.union += pred_count + target_count - inter

    def compute(self) -> torch.Tensor:
        present = self.union > 0
        if self.ignore_index is not None and 0 <= self.ignore_index < self.num_classes:
            present[self.ignore_index] = False
        if not present.any():
            return torch.tensor(0.0, device=self.union.device)
        return (self.intersection[present].float() / self.union[present].float()).mean()


class _SafeCrossEntropyLoss(nn.CrossEntropyLoss):
    """CrossEntropyLoss that returns 0 instead of NaN when all targets are ignored."""

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not target.is_floating_point() and not (target != self.ignore_index).any():
            return (input * 0.0).sum()
        return super().forward(input, target)


class TimmSegmentationModel(_LightningBase):
    """
    PyTorch Lightning module for semantic segmentation using timm encoders with SMP decoders,
    or pure timm models from Hugging Face Hub.
    """

    def __init__(
        self,
        encoder_name: str = "resnet50",
        architecture: str = "unet",
        num_classes: int = 2,
        in_channels: int = 3,
        encoder_weights: str = "imagenet",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        freeze_encoder: bool = False,
        loss_fn: Optional[nn.Module] = None,
        class_weights: Optional[torch.Tensor] = None,
        use_timm_model: bool = False,
        timm_model_name: Optional[str] = None,
        ignore_index: Optional[int] = -100,
        **decoder_kwargs: Any,
    ):
        """
        Initialize TimmSegmentationModel.

        Args:
            encoder_name (str): Name of encoder (e.g., 'resnet50', 'efficientnet_b0').
            architecture (str): Segmentation architecture ('unet', 'unetplusplus', 'deeplabv3',
                'deeplabv3plus', 'fpn', 'pspnet', 'linknet', 'manet', 'pan').
                Ignored if use_timm_model=True.
            num_classes (int): Number of output classes.
            in_channels (int): Number of input channels.
            encoder_weights (str): Pretrained weights for encoder ('imagenet', 'ssl', 'swsl', None).
            learning_rate (float): Learning rate for optimizer.
            weight_decay (float): Weight decay for optimizer.
            freeze_encoder (bool): Freeze encoder weights during training.
            loss_fn (nn.Module, optional): Custom loss function. Defaults to CrossEntropyLoss.
            class_weights (torch.Tensor, optional): Class weights for loss function.
            use_timm_model (bool): If True, load a complete segmentation model from timm/HF Hub
                instead of using SMP architecture. Defaults to False.
            timm_model_name (str, optional): Name or path of timm model from HF Hub
                (e.g., 'hf-hub:timm/segformer_b0.ade_512x512' or 'nvidia/mit-b0').
                Only used if use_timm_model=True.
            ignore_index (int, optional): Mask value to ignore, such as 255 for
                nodata. Ignored pixels are left out of the default
                CrossEntropyLoss and of the IoU metrics; an ignore_index inside
                [0, num_classes) is also left out of the mean IoU. A custom
                loss_fn must handle it itself. None disables it. Defaults to
                -100, PyTorch's default.
            **decoder_kwargs: Additional arguments for decoder (only used with SMP).
        """
        super().__init__()

        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install it with: pip install timm")

        self.save_hyperparameters()

        # Check if using a pure timm model from HF Hub
        if use_timm_model:
            if timm_model_name is None:
                timm_model_name = encoder_name

            # Load model from timm (supports HF Hub with 'hf-hub:' prefix)
            try:
                self.model = timm.create_model(
                    timm_model_name,
                    pretrained=True if encoder_weights else False,
                    num_classes=num_classes,
                    in_chans=in_channels,
                )
                logger.info(f"Loaded timm model: {timm_model_name}")
            except Exception as e:
                raise ValueError(
                    f"Failed to load timm model '{timm_model_name}'. "
                    f"Error: {str(e)}. "
                    f"For HF Hub models, use format 'hf-hub:username/model-name' or 'hf_hub:username/model-name'."
                )
        else:
            # Use SMP architecture with timm encoder
            if not SMP_AVAILABLE:
                raise ImportError(
                    "segmentation-models-pytorch is required. "
                    "Install it with: pip install segmentation-models-pytorch"
                )

            # Create segmentation model with timm encoder using smp.create_model
            try:
                self.model = smp.create_model(
                    arch=architecture,
                    encoder_name=encoder_name,
                    encoder_weights=encoder_weights,
                    in_channels=in_channels,
                    classes=num_classes,
                    **decoder_kwargs,
                )
            except Exception as e:
                # Provide helpful error message
                available_archs = [
                    "unet",
                    "unetplusplus",
                    "manet",
                    "linknet",
                    "fpn",
                    "pspnet",
                    "deeplabv3",
                    "deeplabv3plus",
                    "pan",
                    "upernet",
                ]
                raise ValueError(
                    f"Failed to create model with architecture '{architecture}' and encoder '{encoder_name}'. "
                    f"Error: {str(e)}. "
                    f"Available architectures include: {', '.join(available_archs)}. "
                    f"Please check the segmentation-models-pytorch documentation for supported combinations."
                )

        if freeze_encoder:
            self._freeze_encoder()

        # Set up loss function
        ce_kwargs = {} if ignore_index is None else {"ignore_index": ignore_index}
        if loss_fn is not None:
            self.loss_fn = loss_fn
        elif class_weights is not None:
            self.loss_fn = _SafeCrossEntropyLoss(weight=class_weights, **ce_kwargs)
        else:
            self.loss_fn = _SafeCrossEntropyLoss(**ce_kwargs)

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # IoU metrics pool intersections and unions over the whole epoch.
        self.train_iou = _PooledIoU(num_classes, ignore_index)
        self.val_iou = _PooledIoU(num_classes, ignore_index)
        self.test_iou = _PooledIoU(num_classes, ignore_index)

    def _freeze_encoder(self):
        """Freeze encoder weights."""
        if hasattr(self.model, "encoder"):
            for param in self.model.encoder.parameters():
                param.requires_grad = False
        else:
            # For pure timm models without separate encoder
            if not self.hparams.use_timm_model:
                raise ValueError("Model does not have an encoder attribute to freeze")

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        # Step value: IoU of this batch. Epoch value: IoU over the epoch.
        pred = torch.argmax(logits, dim=1)
        self.train_iou(pred, y)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log(
            "train_iou", self.train_iou, on_step=True, on_epoch=True, prog_bar=True
        )

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        # IoU over the whole validation set, not a mean of per-batch IoUs
        pred = torch.argmax(logits, dim=1)
        self.val_iou.update(pred, y)

        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_iou", self.val_iou, on_epoch=True, prog_bar=True)

        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        # IoU over the whole test set, not a mean of per-batch IoUs
        pred = torch.argmax(logits, dim=1)
        self.test_iou.update(pred, y)

        self.log("test_loss", loss, on_epoch=True)
        self.log("test_iou", self.test_iou, on_epoch=True)

        return loss

    def _compute_iou(self, pred, target, smooth=1e-6):
        """Compute mean IoU across all classes for a single batch."""
        num_classes = self.hparams.num_classes
        ious = []

        for cls in range(num_classes):
            pred_cls = pred == cls
            target_cls = target == cls

            intersection = (pred_cls & target_cls).float().sum()
            union = (pred_cls | target_cls).float().sum()

            if union == 0:
                continue

            iou = (intersection + smooth) / (union + smooth)
            ious.append(iou)

        return (
            torch.stack(ious).mean() if ious else torch.tensor(0.0, device=pred.device)
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }

    def predict_step(self, batch, batch_idx):
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        logits = self(x)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        return {"predictions": preds, "probabilities": probs}


class SegmentationDataset(Dataset):
    """
    Dataset for semantic segmentation with remote sensing imagery.
    """

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        transform: Optional[Callable] = None,
        num_channels: Optional[int] = None,
        normalization_stats: Optional[Union[Dict[str, Any], str]] = None,
    ):
        """
        Initialize SegmentationDataset.

        Args:
            image_paths (List[str]): List of paths to image files.
            mask_paths (List[str]): List of paths to mask files.
            transform (callable, optional): Transform to apply to images and masks.
            num_channels (int, optional): Number of channels to use. If None, uses all.
            normalization_stats (dict or str, optional): Optional multi-band
                normalization statistics dict or path to ``normalization.json``
                produced by :func:`geoai.utils.compute_raster_normalization_stats`.
        """
        from .utils.normalization import resolve_normalization_stats

        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.num_channels = num_channels
        self.normalization_stats = resolve_normalization_stats(normalization_stats)

        if len(image_paths) != len(mask_paths):
            raise ValueError("Number of images must match number of masks")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        import rasterio

        # Load image
        with rasterio.open(self.image_paths[idx]) as src:
            raw_image = src.read()  # Shape: (C, H, W)
            src_nodata_mask: Optional[np.ndarray] = None
            if self.normalization_stats is not None:
                nodatavals = getattr(src, "nodatavals", None)
                src_nd_fallback = getattr(src, "nodata", None)
                n_check = (
                    min(raw_image.shape[0], self.num_channels)
                    if self.num_channels is not None
                    else raw_image.shape[0]
                )
                mask = (
                    ~np.isfinite(raw_image[:n_check])
                    if np.issubdtype(raw_image.dtype, np.floating)
                    else np.zeros(
                        (n_check, raw_image.shape[1], raw_image.shape[2]), dtype=bool
                    )
                )
                for b_i in range(n_check):
                    b_nd = (
                        nodatavals[b_i]
                        if nodatavals is not None and b_i < len(nodatavals)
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
                            mask[b_i] |= raw_image[b_i] == b_nd
                if np.any(mask):
                    src_nodata_mask = mask

            image = raw_image
            # Handle channel selection
            if self.num_channels is not None and image.shape[0] != self.num_channels:
                if image.shape[0] > self.num_channels:
                    image = image[: self.num_channels]
                else:
                    # Pad with zeros if needed
                    padded = np.zeros(
                        (self.num_channels, image.shape[1], image.shape[2]),
                        dtype=image.dtype,
                    )
                    padded[: image.shape[0]] = image
                    image = padded
                    if src_nodata_mask is not None:
                        padded_mask = np.zeros(
                            (self.num_channels, image.shape[1], image.shape[2]),
                            dtype=bool,
                        )
                        padded_mask[: src_nodata_mask.shape[0]] = src_nodata_mask
                        src_nodata_mask = padded_mask

            # Apply explicit multi-sensor normalization stats when provided,
            # otherwise preserve legacy [0, 1] scaling.
            if self.normalization_stats is not None:
                from .utils.normalization import apply_normalization

                image = apply_normalization(
                    image, self.normalization_stats, channel_first=True
                )
                if src_nodata_mask is not None:
                    image = image.copy()
                    image[src_nodata_mask] = 0.0
            else:
                if image.max() > 1.0:
                    image = image / 255.0
                image = image.astype(np.float32)

        # Load mask
        with rasterio.open(self.mask_paths[idx]) as src:
            mask = src.read(1)  # Shape: (H, W)
            mask = mask.astype(np.int64)

        # Convert to tensors
        image = torch.from_numpy(image)
        mask = torch.from_numpy(mask)

        # Apply transforms if provided
        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return image, mask


def train_timm_segmentation(
    train_dataset: Dataset,
    val_dataset: Optional[Dataset] = None,
    test_dataset: Optional[Dataset] = None,
    encoder_name: str = "resnet50",
    architecture: str = "unet",
    num_classes: int = 2,
    in_channels: int = 3,
    encoder_weights: str = "imagenet",
    output_dir: str = "output",
    batch_size: int = 8,
    num_epochs: int = 50,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    num_workers: int = 4,
    freeze_encoder: bool = False,
    class_weights: Optional[List[float]] = None,
    loss_fn: Optional[nn.Module] = None,
    accelerator: str = "auto",
    devices: str = "auto",
    monitor_metric: str = "val_loss",
    mode: str = "min",
    patience: int = 10,
    save_top_k: int = 1,
    checkpoint_path: Optional[str] = None,
    use_timm_model: bool = False,
    timm_model_name: Optional[str] = None,
    ignore_index: Optional[int] = -100,
    normalization_stats: Optional[Union[Dict[str, Any], str]] = None,
    save_normalization: bool = True,
    **kwargs: Any,
) -> TimmSegmentationModel:
    """
    Train a semantic segmentation model using timm encoder.

    Args:
        train_dataset (Dataset): Training dataset.
        val_dataset (Dataset, optional): Validation dataset.
        test_dataset (Dataset, optional): Test dataset.
        encoder_name (str): Name of timm encoder.
        architecture (str): Segmentation architecture.
        num_classes (int): Number of output classes.
        in_channels (int): Number of input channels.
        encoder_weights (str): Pretrained weights for encoder.
        output_dir (str): Directory to save outputs.
        batch_size (int): Batch size for training.
        num_epochs (int): Number of training epochs.
        learning_rate (float): Learning rate.
        weight_decay (float): Weight decay for optimizer.
        num_workers (int): Number of data loading workers.
        freeze_encoder (bool): Freeze encoder during training.
        class_weights (List[float], optional): Class weights for loss. Ignored
            when *loss_fn* is provided.
        loss_fn (nn.Module, optional): Custom loss function. Overrides
            *class_weights* when provided. You can pass any PyTorch loss
            module, including ``DiceLoss``, ``TverskyLoss``, or
            ``UnifiedFocalLoss`` from ``geoai.landcover_train``.
        accelerator (str): Accelerator type ('auto', 'gpu', 'cpu').
        devices (str): Devices to use.
        monitor_metric (str): Metric to monitor for checkpointing.
        mode (str): 'min' or 'max' for monitor_metric.
        patience (int): Early stopping patience.
        save_top_k (int): Number of best models to save.
        checkpoint_path (str, optional): Path to checkpoint to resume from.
        use_timm_model (bool): Load complete segmentation model from timm/HF Hub.
        timm_model_name (str, optional): Model name from HF Hub (e.g., 'hf-hub:nvidia/mit-b0').
        ignore_index (int, optional): Mask value to ignore in the default loss
            and the IoU metrics (e.g. 255 for nodata). None disables it.
            Defaults to -100.
        normalization_stats (dict or str, optional): Normalization statistics
            dict or path to ``normalization.json`` describing the preprocessing
            applied by ``train_dataset`` (and ``val_dataset``). For
            :class:`SegmentationDataset` instances, this is validated against
            the dataset's ``normalization_stats`` (or derived from it when
            omitted) so the published sidecar always matches training inputs.
            For custom ``Dataset`` subclasses that do not expose a
            ``normalization_stats`` attribute, passing ``normalization_stats``
            attests that the dataset applies the same preprocessing.
        save_normalization (bool): If True and resolved normalization stats are
            available, write ``normalization.json`` alongside saved checkpoints.
            Defaults to True.
        **kwargs: Additional arguments for PyTorch Lightning Trainer. These
            override the defaults set here; ``callbacks`` are added to the
            built-in checkpoint and early-stopping callbacks. If
            ``logger`` is replaced, ``training_history.pth`` has no curves.

    Returns:
        TimmSegmentationModel: Trained model.
    """
    if not LIGHTNING_AVAILABLE:
        raise ImportError(
            "PyTorch Lightning is required. Install it with: pip install lightning"
        )

    # Resolve and validate normalization stats against dataset preprocessing
    # before creating models or writing any files.
    resolved_norm = None
    if normalization_stats is not None:
        from .utils.normalization import resolve_normalization_stats

        resolved_norm = resolve_normalization_stats(normalization_stats)

    if isinstance(train_dataset, SegmentationDataset):
        ds_norm = train_dataset.normalization_stats
        if resolved_norm is not None:
            if ds_norm is None:
                raise ValueError(
                    "normalization_stats was passed to train_timm_segmentation, "
                    "but train_dataset (SegmentationDataset) was constructed "
                    "without normalization_stats. Pass normalization_stats when "
                    "creating train_dataset so training inputs match the saved "
                    "metadata."
                )
            if ds_norm != resolved_norm:
                raise ValueError(
                    "normalization_stats passed to train_timm_segmentation does "
                    "not match train_dataset.normalization_stats."
                )
        elif ds_norm is not None:
            resolved_norm = ds_norm

        if val_dataset is not None and isinstance(val_dataset, SegmentationDataset):
            if val_dataset.normalization_stats != ds_norm:
                raise ValueError(
                    "train_dataset and val_dataset have mismatched "
                    "normalization_stats."
                )
    else:
        ds_norm = getattr(train_dataset, "normalization_stats", None)
        if (
            resolved_norm is not None
            and ds_norm is not None
            and ds_norm != resolved_norm
        ):
            raise ValueError(
                "normalization_stats passed to train_timm_segmentation does "
                "not match train_dataset.normalization_stats."
            )
        if resolved_norm is None and isinstance(ds_norm, dict):
            resolved_norm = ds_norm

    # Convert class weights to tensor if provided
    weight_tensor = None
    if class_weights is not None:
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32)

    # Create model before creating or modifying output directory artifacts
    model = TimmSegmentationModel(
        encoder_name=encoder_name,
        architecture=architecture,
        num_classes=num_classes,
        in_channels=in_channels,
        encoder_weights=encoder_weights,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        freeze_encoder=freeze_encoder,
        class_weights=weight_tensor,
        loss_fn=loss_fn,
        use_timm_model=use_timm_model,
        timm_model_name=timm_model_name,
        ignore_index=ignore_index,
    )

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    model_dir = os.path.join(output_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

    # Set up callbacks: publish normalization.json only when a checkpoint is
    # actually written so failed setup never clobbers an existing sidecar.
    callbacks = []

    checkpoint_callback = _NormalizationModelCheckpoint(
        dirpath=model_dir,
        filename=f"{encoder_name}_{architecture}_{{epoch:02d}}_{{val_loss:.4f}}",
        monitor=monitor_metric,
        mode=mode,
        save_top_k=save_top_k,
        save_last=True,
        verbose=True,
        normalization_stats=resolved_norm,
        save_normalization=save_normalization,
    )
    callbacks.append(checkpoint_callback)

    # Early stopping
    early_stop_callback = EarlyStopping(
        monitor=monitor_metric,
        patience=patience,
        mode=mode,
        verbose=True,
    )
    callbacks.append(early_stop_callback)

    # Set up logger
    csv_logger = CSVLogger(model_dir, name="lightning_logs")

    # Create trainer; user kwargs override the defaults and
    # user callbacks are added to ours.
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

    # Train model
    logger.info(
        f"Training {encoder_name} {architecture} for "
        f"{trainer_kwargs['max_epochs']} epochs..."
    )
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=checkpoint_path,
    )

    # Test if test dataset provided
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        logger.info("Testing model on test set...")
        trainer.test(model, dataloaders=test_loader)

    logger.info(f"Best model saved at: {checkpoint_callback.best_model_path}")

    # Save training history in compatible format
    metrics = trainer.logged_metrics
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_iou": [],
        "epochs": [],
    }

    # Extract metrics from logger
    import pandas as pd
    import glob

    # Only read this run's metrics; a reused output_dir holds older ones, and
    # the user may have replaced our logger.
    loggers = trainer_kwargs["logger"]
    if not isinstance(loggers, (list, tuple)):
        loggers = [loggers]
    csv_files = []
    if csv_logger in loggers:
        csv_files = glob.glob(os.path.join(csv_logger.log_dir, "metrics.csv"))
    else:
        logger.warning(
            "The default CSV logger was replaced, so training_history.pth will "
            "contain no training curves."
        )
    if csv_files:
        df = pd.read_csv(csv_files[0])

        # Group by epoch to get epoch-level metrics
        epoch_data = df.groupby("epoch").last().reset_index()

        if "train_loss_epoch" in epoch_data.columns:
            history["train_loss"] = epoch_data["train_loss_epoch"].dropna().tolist()
        if "val_loss" in epoch_data.columns:
            history["val_loss"] = epoch_data["val_loss"].dropna().tolist()
        if "val_iou" in epoch_data.columns:
            history["val_iou"] = epoch_data["val_iou"].dropna().tolist()
        if "epoch" in epoch_data.columns:
            history["epochs"] = epoch_data["epoch"].dropna().tolist()

    # Save history
    history_path = os.path.join(model_dir, "training_history.pth")
    torch.save(history, history_path)
    logger.info(f"Training history saved to: {history_path}")

    return model


def predict_segmentation(
    model: Union[TimmSegmentationModel, nn.Module],
    image_paths: List[str],
    batch_size: int = 8,
    num_workers: int = 4,
    device: Optional[str] = None,
    return_probabilities: bool = False,
    normalization_stats: Optional[Union[Dict[str, Any], str]] = None,
    num_channels: Optional[int] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Make predictions on images using a trained segmentation model.

    Args:
        model: Trained model.
        image_paths: List of paths to images.
        batch_size: Batch size for inference.
        num_workers: Number of data loading workers.
        device: Device to use ('cuda', 'cpu', etc.). Auto-detected if None.
        return_probabilities: If True, return both predictions and probabilities.
        normalization_stats: Optional normalization stats dict or path to
            ``normalization.json``.
        num_channels: Optional number of input channels to select (matching
            training). When ``None``, reuses ``model.hparams.in_channels`` if
            ``model`` is a :class:`TimmSegmentationModel`; otherwise reads all
            bands.

    Returns:
        predictions: Array of predicted segmentation masks.
        probabilities (optional): Array of class probabilities if return_probabilities=True.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    resolved_norm_stats = None
    if normalization_stats is not None:
        from .utils.normalization import resolve_normalization_stats

        resolved_norm_stats = resolve_normalization_stats(normalization_stats)

    effective_num_channels = num_channels
    if effective_num_channels is None and isinstance(model, TimmSegmentationModel):
        hparams = getattr(model, "hparams", None)
        if hparams is not None and "in_channels" in hparams:
            effective_num_channels = int(hparams["in_channels"])

    # Create dummy masks for dataset
    dummy_masks = image_paths  # Use image paths as placeholders
    dataset = SegmentationDataset(
        image_paths,
        dummy_masks,
        num_channels=effective_num_channels,
        normalization_stats=resolved_norm_stats,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    model.eval()
    model = model.to(device)

    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, _ in tqdm(loader, desc="Making predictions"):
            images = images.to(device)

            if isinstance(model, TimmSegmentationModel):
                logits = model(images)
            else:
                logits = model(images)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.append(preds.cpu().numpy())
            if return_probabilities:
                all_probs.append(probs.cpu().numpy())

    predictions = np.concatenate(all_preds)

    if return_probabilities:
        probabilities = np.concatenate(all_probs)
        return predictions, probabilities

    return predictions


def train_timm_segmentation_model(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    input_format: str = "directory",
    encoder_name: str = "resnet50",
    architecture: str = "unet",
    encoder_weights: str = "imagenet",
    num_channels: int = 3,
    num_classes: int = 2,
    batch_size: int = 8,
    num_epochs: int = 50,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 4,
    freeze_encoder: bool = False,
    class_weights: Optional[List[float]] = None,
    loss_fn: Optional[nn.Module] = None,
    monitor_metric: str = "val_iou",
    mode: str = "max",
    patience: int = 10,
    save_top_k: int = 1,
    verbose: bool = True,
    device: Optional[str] = None,
    use_timm_model: bool = False,
    timm_model_name: Optional[str] = None,
    train_transforms: Optional[Callable] = None,
    val_transforms: Optional[Callable] = None,
    ignore_index: Optional[int] = -100,
    normalization_stats: Optional[Union[Dict[str, Any], str]] = None,
    save_normalization: bool = True,
    **kwargs: Any,
) -> torch.nn.Module:
    """
    Train a semantic segmentation model using timm encoder (simplified interface).

    This is a simplified function that takes image and label directories and handles
    the dataset creation automatically, similar to train_segmentation_model.

    Args:
        images_dir (str): Directory containing image GeoTIFF files (for 'directory' format),
            or root directory containing images/ subdirectory (for 'yolo' format),
            or directory containing images (for 'coco' format).
        labels_dir (str): Directory containing label GeoTIFF files (for 'directory' format),
            or path to COCO annotations JSON file (for 'coco' format),
            or not used (for 'yolo' format - labels are in images_dir/labels/).
        output_dir (str): Directory to save model checkpoints and results.
        input_format (str): Input data format - 'directory' (default), 'coco', or 'yolo'.
            - 'directory': Standard directory structure with separate images_dir and labels_dir
            - 'coco': COCO JSON format (labels_dir should be path to instances.json)
            - 'yolo': YOLO format (images_dir is root with images/ and labels/ subdirectories)
        encoder_name (str): Name of timm encoder (e.g., 'resnet50', 'efficientnet_b3').
        architecture (str): Segmentation architecture ('unet', 'unetplusplus', 'deeplabv3',
            'deeplabv3plus', 'fpn', 'pspnet', 'linknet', 'manet', 'pan').
        encoder_weights (str): Pretrained weights ('imagenet', 'ssl', 'swsl', None).
        num_channels (int): Number of input channels.
        num_classes (int): Number of output classes.
        batch_size (int): Batch size for training.
        num_epochs (int): Number of training epochs.
        learning_rate (float): Learning rate.
        weight_decay (float): Weight decay for optimizer.
        val_split (float): Validation split ratio (0-1).
        seed (int): Random seed for reproducibility.
        num_workers (int): Number of data loading workers.
        freeze_encoder (bool): Freeze encoder during training.
        class_weights (list of float, optional): Weights for each class in the
            loss function. Useful for imbalanced datasets. Ignored when *loss_fn*
            is provided. Defaults to None.
        loss_fn (nn.Module, optional): Custom loss function. Overrides
            *class_weights* when provided. You can pass any PyTorch loss
            module, including ``DiceLoss``, ``TverskyLoss``, or
            ``UnifiedFocalLoss`` from ``geoai.landcover_train``.
        monitor_metric (str): Metric to monitor ('val_loss' or 'val_iou').
        mode (str): 'min' for loss, 'max' for metrics.
        patience (int): Early stopping patience.
        save_top_k (int): Number of best models to save.
        verbose (bool): Print training progress.
        device (str, optional): Device to use. Auto-detected if None.
        use_timm_model (bool): Load complete segmentation model from timm/HF Hub.
        timm_model_name (str, optional): Model name from HF Hub (e.g., 'hf-hub:nvidia/mit-b0').
        train_transforms (callable, optional): Custom transforms for training data.
            Should be a callable that accepts (image, mask) tensors and returns
            transformed (image, mask). Both image and mask should be torch.Tensor
            objects. The image tensor is in CHW format (channels, height, width),
            and the mask tensor in HW format (height, width). If None, no
            augmentation is applied. Defaults to None.
        val_transforms (callable, optional): Custom transforms for validation data.
            Same signature as train_transforms. If None, no augmentation is
            applied. Defaults to None.
        ignore_index (int, optional): Mask value to ignore in the default loss
            and the IoU metrics, e.g. 255 for nodata pixels. None disables it.
            Defaults to -100.
        **kwargs: Additional arguments for training.

    Returns:
        torch.nn.Module: Trained model.
    """
    import glob
    from sklearn.model_selection import train_test_split
    from .train import parse_coco_annotations, parse_yolo_annotations

    if not LIGHTNING_AVAILABLE:
        raise ImportError(
            "PyTorch Lightning is required. Install it with: pip install lightning"
        )

    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Get image and label paths based on input format
    if input_format.lower() == "coco":
        # Parse COCO format annotations
        if verbose:
            logger.info(f"Loading COCO format annotations from {labels_dir}")
        # For COCO format, labels_dir is path to instances.json
        # Labels are typically in a "labels" directory parallel to "annotations"
        coco_root = os.path.dirname(os.path.dirname(labels_dir))  # Go up two levels
        labels_directory = os.path.join(coco_root, "labels")
        image_paths, label_paths = parse_coco_annotations(
            labels_dir, images_dir, labels_directory
        )
    elif input_format.lower() == "yolo":
        # Parse YOLO format annotations
        if verbose:
            logger.info(f"Loading YOLO format data from {images_dir}")
        image_paths, label_paths = parse_yolo_annotations(images_dir)
    else:
        # Default: directory format
        image_paths = sorted(
            glob.glob(os.path.join(images_dir, "*.tif"))
            + glob.glob(os.path.join(images_dir, "*.tiff"))
        )
        label_paths = sorted(
            glob.glob(os.path.join(labels_dir, "*.tif"))
            + glob.glob(os.path.join(labels_dir, "*.tiff"))
        )

    if len(image_paths) == 0:
        raise ValueError(f"No images found")
    if len(label_paths) == 0:
        raise ValueError(f"No labels found")
    if len(image_paths) != len(label_paths):
        raise ValueError(
            f"Number of images ({len(image_paths)}) doesn't match "
            f"number of labels ({len(label_paths)})"
        )

    if verbose:
        logger.info(f"Found {len(image_paths)} image-label pairs")

    # Split into train and validation
    train_images, val_images, train_labels, val_labels = train_test_split(
        image_paths, label_paths, test_size=val_split, random_state=seed
    )

    if verbose:
        logger.info(f"Training samples: {len(train_images)}")
        logger.info(f"Validation samples: {len(val_images)}")

    # Resolve normalization stats once so train, val, and the sidecar share
    # the exact same snapshot even if a path is updated on disk.
    resolved_norm_stats = None
    if normalization_stats is not None:
        from .utils.normalization import resolve_normalization_stats

        resolved_norm_stats = resolve_normalization_stats(normalization_stats)

    # Create datasets
    train_dataset = SegmentationDataset(
        image_paths=train_images,
        mask_paths=train_labels,
        num_channels=num_channels,
        transform=train_transforms,
        normalization_stats=resolved_norm_stats,
    )

    val_dataset = SegmentationDataset(
        image_paths=val_images,
        mask_paths=val_labels,
        num_channels=num_channels,
        transform=val_transforms,
        normalization_stats=resolved_norm_stats,
    )

    if device is None:
        lightning_accelerator = "auto"
    elif isinstance(device, str) and device.lower().startswith("cuda"):
        lightning_accelerator = "gpu"
        if ":" in device and "devices" not in kwargs:
            kwargs["devices"] = [int(device.split(":", 1)[1])]
    else:
        lightning_accelerator = device

    # Train model
    model = train_timm_segmentation(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=None,
        encoder_name=encoder_name,
        architecture=architecture,
        num_classes=num_classes,
        in_channels=num_channels,
        encoder_weights=encoder_weights,
        output_dir=output_dir,
        batch_size=batch_size,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_workers=num_workers,
        freeze_encoder=freeze_encoder,
        class_weights=class_weights,
        loss_fn=loss_fn,
        accelerator=lightning_accelerator,
        monitor_metric=monitor_metric,
        mode=mode,
        patience=patience,
        save_top_k=save_top_k,
        use_timm_model=use_timm_model,
        timm_model_name=timm_model_name,
        ignore_index=ignore_index,
        normalization_stats=resolved_norm_stats,
        save_normalization=save_normalization,
        **kwargs,
    )

    if verbose:
        logger.info(f"Training completed. Model saved to {output_dir}")

    return model.model  # Return the underlying model


def timm_semantic_segmentation(
    input_path: str,
    output_path: str,
    model_path: str,
    encoder_name: str = "resnet50",
    architecture: str = "unet",
    num_channels: int = 3,
    num_classes: int = 2,
    window_size: int = 512,
    overlap: int = 256,
    batch_size: int = 4,
    device: Optional[str] = None,
    quiet: bool = False,
    use_timm_model: bool = False,
    timm_model_name: Optional[str] = None,
    probability_path: Optional[str] = None,
    probability_threshold: Optional[float] = None,
    save_class_probabilities: bool = False,
    normalization_stats: Optional[Union[Dict[str, Any], str]] = None,
    **kwargs: Any,
) -> None:
    """
    Perform semantic segmentation on a raster using a trained timm model.

    This function performs inference on a GeoTIFF using a sliding window approach
    and saves the result as a georeferenced raster. Overlapping windows are blended
    using edge-distance weighted averaging of class probabilities.

    The nodata value of the input is kept in the mask unless a pixel is
    predicted as that value, which would hide it (for example class 0 when
    the input nodata is 0). In that case the mask has no nodata value.
    Probability rasters keep the input value.

    Args:
        input_path (str): Path to input GeoTIFF file.
        output_path (str): Path to save output mask.
        model_path (str): Path to trained model checkpoint (.ckpt or .pth).
        encoder_name (str): Name of timm encoder used in training.
        architecture (str): Segmentation architecture used in training.
        num_channels (int): Number of input channels.
        num_classes (int): Number of output classes.
        window_size (int): Size of sliding window for inference.
        overlap (int): Overlap between adjacent windows. Must satisfy
            ``0 <= overlap < window_size``.
        batch_size (int): Batch size for inference.
        device (str, optional): Device to use. Auto-detected if None.
        quiet (bool): If True, suppress progress messages.
        use_timm_model (bool): If True, model was trained with timm model from HF Hub.
        timm_model_name (str, optional): Model name from HF Hub used during training.
        probability_path (str, optional): Path to save probability map. If provided,
            the normalized class probabilities will be saved as a multi-band raster.
        probability_threshold (float, optional): Probability threshold for binary
            classification. Only valid when num_classes=2. Pixels with class 1
            probability >= threshold are classified as 1, otherwise 0.
        save_class_probabilities (bool): If True and probability_path is provided,
            save individual per-class probability files in addition to the
            multi-band probability raster.
        normalization_stats (dict or str, optional): Optional per-band normalization
            statistics dict or path to ``normalization.json``. When None,
            automatically checks ``<model_path>.normalization.json`` (honoring an
            explicit ``None`` contract) and then a sibling ``normalization.json``
            next to ``model_path``; falls back to legacy ``/ 255.0`` scaling when
            no sidecar is present.
        **kwargs: Additional arguments.
    """
    import json
    import rasterio
    from rasterio.windows import Window

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # A stride of zero or less would divide by zero or produce no windows, and a
    # stride larger than the window would leave gaps between windows.
    if not 0 <= overlap < window_size:
        raise ValueError(
            "overlap must satisfy 0 <= overlap < window_size, "
            f"got overlap={overlap} and window_size={window_size}"
        )

    # Validate probability_threshold
    if probability_threshold is not None:
        if not (0 <= probability_threshold <= 1):
            raise ValueError("probability_threshold must be between 0 and 1")
        if num_classes != 2:
            raise ValueError(
                "probability_threshold is only supported for binary "
                "classification (num_classes=2)"
            )

    # Load model
    if model_path.endswith(".ckpt"):
        model = TimmSegmentationModel.load_from_checkpoint(
            model_path,
            encoder_name=encoder_name,
            architecture=architecture,
            num_classes=num_classes,
            in_channels=num_channels,
            use_timm_model=use_timm_model,
            timm_model_name=timm_model_name,
        )
        model = model.model  # Get underlying model
    else:
        # Load state dict
        if use_timm_model:
            # Load pure timm model
            if timm_model_name is None:
                timm_model_name = encoder_name

            model = timm.create_model(
                timm_model_name,
                pretrained=False,
                num_classes=num_classes,
                in_chans=num_channels,
            )
        else:
            # Load SMP model
            import segmentation_models_pytorch as smp

            try:
                model = smp.create_model(
                    arch=architecture,
                    encoder_name=encoder_name,
                    encoder_weights=None,
                    in_channels=num_channels,
                    classes=num_classes,
                )
            except Exception as e:
                raise ValueError(
                    f"Failed to create model with architecture '{architecture}' and encoder '{encoder_name}'. "
                    f"Error: {str(e)}"
                )

        checkpoint = _safe_torch_load(model_path, map_location=device)
        # Extract state_dict from common checkpoint wrapper formats
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in checkpoint:
                    checkpoint = checkpoint[key]
                    break
        state_dict = checkpoint
        # Remove 'module.' prefix if present (from DataParallel training)
        if any(key.startswith("module.") for key in state_dict.keys()):
            state_dict = {
                key.replace("module.", ""): value for key, value in state_dict.items()
            }
        model.load_state_dict(state_dict)

    model.eval()
    model = model.to(device)

    # Resolve normalization stats once before the tile loop
    from .utils.normalization import (
        NORMALIZATION_STATS_FILENAME,
        apply_normalization,
        load_normalization_stats,
        resolve_normalization_stats,
    )

    resolved_norm_stats: Optional[Dict[str, Any]] = None
    if normalization_stats is not None:
        resolved_norm_stats = resolve_normalization_stats(normalization_stats)
    else:
        abs_model_path = os.path.abspath(model_path)
        per_ckpt_norm = f"{abs_model_path}.normalization.json"
        if os.path.isfile(per_ckpt_norm):
            with open(per_ckpt_norm, "r", encoding="utf-8") as fh:
                contract = json.load(fh)
            if isinstance(contract, dict) and "normalization_stats" in contract:
                cfg_norm = contract["normalization_stats"]
                resolved_norm_stats = (
                    resolve_normalization_stats(cfg_norm)
                    if cfg_norm is not None
                    else None
                )
            elif isinstance(contract, dict):
                resolved_norm_stats = resolve_normalization_stats(contract)
        else:
            sibling_norm = os.path.join(
                os.path.dirname(abs_model_path), NORMALIZATION_STATS_FILENAME
            )
            if os.path.isfile(sibling_norm):
                resolved_norm_stats = load_normalization_stats(sibling_norm)

    # Read input raster
    with rasterio.open(input_path) as src:
        meta = src.meta.copy()
        height, width = src.shape

        # Calculate number of windows. A side no longer than the overlap still needs
        # one window, which is padded to window_size below.
        stride = window_size - overlap
        n_rows = max(1, int(np.ceil((height - overlap) / stride)))
        n_cols = max(1, int(np.ceil((width - overlap) / stride)))

        if not quiet:
            logger.info(f"Processing {n_rows} x {n_cols} = {n_rows * n_cols} windows")

        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        # Initialize probability accumulators for proper overlap blending
        prob_accumulator = np.zeros((num_classes, height, width), dtype=np.float32)
        count_accumulator = np.zeros((height, width), dtype=np.float32)

        def _flush_batch(
            batch_imgs: List[np.ndarray],
            batch_bounds: List[Tuple[int, int, int, int, int, int]],
        ) -> None:
            batch_tensor = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(device)
            logits = model(batch_tensor)
            batch_probs = torch.softmax(logits, dim=1).cpu().numpy()

            for probs, (row_start, col_start, row_end, col_end, h, w) in zip(
                batch_probs, batch_bounds
            ):
                # Crop to actual size [C, h, w]
                probs = probs[:, :h, :w]

                # Create edge-distance weight matrix for blending, tapering only
                # edges that face an adjacent window so outer raster borders keep
                # full weight.
                if overlap <= 1:
                    weight = np.ones((h, w), dtype=np.float32)
                else:
                    half_overlap = overlap / 2.0
                    y_grid, x_grid = np.mgrid[0:h, 0:w]
                    full = np.full((h, w), half_overlap, dtype=np.float32)

                    dist_from_left = (
                        x_grid.astype(np.float32) if col_start > 0 else full
                    )
                    dist_from_right = (
                        (w - x_grid - 1).astype(np.float32) if col_end < width else full
                    )
                    dist_from_top = y_grid.astype(np.float32) if row_start > 0 else full
                    dist_from_bottom = (
                        (h - y_grid - 1).astype(np.float32)
                        if row_end < height
                        else full
                    )

                    edge_distance = np.minimum.reduce(
                        [
                            dist_from_left,
                            dist_from_right,
                            dist_from_top,
                            dist_from_bottom,
                        ]
                    )
                    edge_distance = np.minimum(edge_distance, half_overlap)
                    weight = np.maximum(edge_distance / half_overlap, 0.1).astype(
                        np.float32
                    )

                # Accumulate weighted probabilities for each class
                y_slice = slice(row_start, row_end)
                x_slice = slice(col_start, col_end)

                for class_idx in range(num_classes):
                    prob_accumulator[class_idx, y_slice, x_slice] += (
                        probs[class_idx] * weight
                    )

                # Update weight accumulator
                count_accumulator[y_slice, x_slice] += weight

        # Process windows in batches up to batch_size
        batch_imgs: List[np.ndarray] = []
        batch_bounds: List[Tuple[int, int, int, int, int, int]] = []
        with torch.no_grad():
            for i in tqdm(range(n_rows), disable=quiet, desc="Processing rows"):
                for j in range(n_cols):
                    # Calculate window bounds
                    row_start = i * stride
                    col_start = j * stride
                    row_end = min(row_start + window_size, height)
                    col_end = min(col_start + window_size, width)

                    # Read window
                    window = Window(
                        col_start, row_start, col_end - col_start, row_end - row_start
                    )
                    raw_img = src.read(window=window)

                    # Handle channel selection and build source NoData mask before padding
                    src_nodata_mask: Optional[np.ndarray] = None
                    if resolved_norm_stats is not None:
                        src_c = min(raw_img.shape[0], num_channels)
                        nodatavals = getattr(src, "nodatavals", None)
                        src_nd_fallback = getattr(src, "nodata", None)
                        nd_mask = np.zeros(
                            (num_channels, raw_img.shape[1], raw_img.shape[2]),
                            dtype=bool,
                        )
                        if np.issubdtype(raw_img.dtype, np.floating):
                            nd_mask[:src_c] |= ~np.isfinite(raw_img[:src_c])
                        for b_i in range(src_c):
                            b_nd = (
                                nodatavals[b_i]
                                if nodatavals is not None and b_i < len(nodatavals)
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
                                    if np.issubdtype(raw_img.dtype, np.floating):
                                        nd_mask[b_i] |= raw_img[
                                            b_i
                                        ] == raw_img.dtype.type(b_nd)
                                    else:
                                        nd_mask[b_i] |= raw_img[b_i] == b_nd
                        if bool(np.any(nd_mask)):
                            src_nodata_mask = nd_mask

                    img = raw_img
                    if img.shape[0] > num_channels:
                        img = img[:num_channels]
                    elif img.shape[0] < num_channels:
                        padded = np.zeros(
                            (num_channels, img.shape[1], img.shape[2]),
                            dtype=img.dtype,
                        )
                        padded[: img.shape[0]] = img
                        img = padded

                    # Normalize before spatial edge padding
                    if resolved_norm_stats is not None:
                        img = apply_normalization(
                            img, resolved_norm_stats, channel_first=True
                        )
                        if src_nodata_mask is not None:
                            img = img.copy()
                            img[src_nodata_mask] = 0.0
                    else:
                        if img.max() > 1.0:
                            img = img / 255.0
                        img = img.astype(np.float32)

                    # Pad edge windows if necessary
                    h, w = img.shape[1], img.shape[2]
                    if h < window_size or w < window_size:
                        padded = np.zeros(
                            (num_channels, window_size, window_size), dtype=np.float32
                        )
                        padded[:, :h, :w] = img
                        img = padded

                    batch_imgs.append(img)
                    batch_bounds.append((row_start, col_start, row_end, col_end, h, w))

                    if len(batch_imgs) == batch_size:
                        _flush_batch(batch_imgs, batch_bounds)
                        batch_imgs.clear()
                        batch_bounds.clear()

            if batch_imgs:
                _flush_batch(batch_imgs, batch_bounds)
                batch_imgs.clear()
                batch_bounds.clear()

        # Calculate final mask from accumulated probabilities
        output = np.zeros((height, width), dtype=np.uint8)
        valid_pixels = count_accumulator > 0

        # Normalize accumulated probabilities by weights
        normalized_probs = np.zeros_like(prob_accumulator)
        if np.any(valid_pixels):
            for class_idx in range(num_classes):
                normalized_probs[class_idx, valid_pixels] = (
                    prob_accumulator[class_idx, valid_pixels]
                    / count_accumulator[valid_pixels]
                )

            # Apply threshold for binary classification or use argmax
            if probability_threshold is not None and num_classes == 2:
                output[valid_pixels] = (
                    normalized_probs[1, valid_pixels] >= probability_threshold
                ).astype(np.uint8)
                if not quiet:
                    logger.info(f"Using probability threshold: {probability_threshold}")
            else:
                output[valid_pixels] = np.argmax(
                    normalized_probs[:, valid_pixels], axis=0
                ).astype(np.uint8)

    # Save output
    meta.update({"driver": "GTiff", "count": 1, "dtype": "uint8", "compress": "lzw"})
    _clear_incompatible_nodata(meta, "uint8")

    out_dir = os.path.abspath(os.path.dirname(output_path))
    os.makedirs(out_dir, exist_ok=True)

    # The probability maps below reuse meta and keep the inherited nodata
    out_meta = meta.copy()
    _clear_predicted_nodata(out_meta, output)
    with rasterio.open(output_path, "w", **out_meta) as dst:
        dst.write(output, 1)

    if not quiet:
        logger.info(f"Segmentation saved to {output_path}")

    # Save probability map if requested
    if probability_path is not None:
        prob_dir = os.path.abspath(os.path.dirname(probability_path))
        os.makedirs(prob_dir, exist_ok=True)

        # Prepare probability output metadata
        prob_meta = meta.copy()
        prob_meta.update({"count": num_classes, "dtype": "float32"})

        # Save normalized probabilities as multi-band raster
        with rasterio.open(probability_path, "w", **prob_meta) as dst:
            for class_idx in range(num_classes):
                dst.write(normalized_probs[class_idx], class_idx + 1)

        if not quiet:
            logger.info(f"Saved probability map to {probability_path}")

        # Save individual class probabilities if requested
        if save_class_probabilities:
            single_band_meta = meta.copy()
            single_band_meta.update({"count": 1, "dtype": "float32"})

            prob_base = os.path.splitext(probability_path)[0]
            prob_ext = os.path.splitext(probability_path)[1]

            for class_idx in range(num_classes):
                class_prob_path = f"{prob_base}_class_{class_idx}{prob_ext}"

                with rasterio.open(class_prob_path, "w", **single_band_meta) as dst:
                    dst.write(normalized_probs[class_idx], 1)

                if not quiet:
                    logger.info(
                        f"Saved class {class_idx} probability to {class_prob_path}"
                    )


def push_timm_model_to_hub(
    model_path: str,
    repo_id: str,
    encoder_name: str = "resnet50",
    architecture: str = "unet",
    num_channels: int = 3,
    num_classes: int = 2,
    use_timm_model: bool = False,
    timm_model_name: Optional[str] = None,
    commit_message: Optional[str] = None,
    private: bool = False,
    token: Optional[str] = None,
    **kwargs: Any,
) -> Optional[str]:
    """
    Push a trained timm segmentation model to Hugging Face Hub.

    Args:
        model_path (str): Path to trained model checkpoint (.ckpt or .pth).
        repo_id (str): Repository ID on HF Hub (e.g., 'username/model-name').
        encoder_name (str): Name of timm encoder used in training.
        architecture (str): Segmentation architecture used in training.
        num_channels (int): Number of input channels.
        num_classes (int): Number of output classes.
        use_timm_model (bool): If True, model was trained with pure timm model.
        timm_model_name (str, optional): Model name from HF Hub used during training.
        commit_message (str, optional): Commit message for the upload.
        private (bool): Whether to make the repository private.
        token (str, optional): HuggingFace API token. If None, uses logged-in token.
        **kwargs: Additional arguments for push_to_hub.

    Returns:
        str: URL of the uploaded model on HF Hub, or None if
        ``huggingface_hub`` is not installed.
    """
    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        logger.error(
            "huggingface_hub is required to push models. "
            "Install it with: pip install huggingface-hub"
        )
        return None

    # Load model
    if model_path.endswith(".ckpt"):
        lightning_model = TimmSegmentationModel.load_from_checkpoint(
            model_path,
            encoder_name=encoder_name,
            architecture=architecture,
            num_classes=num_classes,
            in_channels=num_channels,
            use_timm_model=use_timm_model,
            timm_model_name=timm_model_name,
        )
        model = lightning_model.model
    else:
        # Load state dict
        if use_timm_model:
            if timm_model_name is None:
                timm_model_name = encoder_name

            model = timm.create_model(
                timm_model_name,
                pretrained=False,
                num_classes=num_classes,
                in_chans=num_channels,
            )
        else:
            import segmentation_models_pytorch as smp

            model = smp.create_model(
                arch=architecture,
                encoder_name=encoder_name,
                encoder_weights=None,
                in_channels=num_channels,
                classes=num_classes,
            )

        checkpoint = _safe_torch_load(model_path, map_location="cpu")
        # Extract state_dict from common checkpoint wrapper formats
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in checkpoint:
                    checkpoint = checkpoint[key]
                    break
        state_dict = checkpoint
        # Remove 'module.' prefix if present (from DataParallel training)
        if any(key.startswith("module.") for key in state_dict.keys()):
            state_dict = {
                key.replace("module.", ""): value for key, value in state_dict.items()
            }
        model.load_state_dict(state_dict)

    # Create repository if it doesn't exist
    api = HfApi(token=token)
    try:
        create_repo(repo_id, private=private, token=token, exist_ok=True)
    except Exception as e:
        logger.warning(f"Repository creation note: {e}")

    # Save model configuration
    config = {
        "encoder_name": encoder_name,
        "architecture": architecture,
        "num_channels": num_channels,
        "num_classes": num_classes,
        "use_timm_model": use_timm_model,
        "timm_model_name": timm_model_name,
        "model_type": "timm_segmentation",
    }

    # Save model state dict to temporary file
    import tempfile
    import json

    with tempfile.TemporaryDirectory() as tmpdir:
        # Save model state dict
        model_save_path = os.path.join(tmpdir, "model.pth")
        torch.save(model.state_dict(), model_save_path)

        # Save config
        config_path = os.path.join(tmpdir, "config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

        # Upload files
        if commit_message is None:
            commit_message = f"Upload {architecture} with {encoder_name} encoder"

        api.upload_folder(
            folder_path=tmpdir,
            repo_id=repo_id,
            commit_message=commit_message,
            token=token,
            **kwargs,
        )

    url = f"https://huggingface.co/{repo_id}"
    logger.info(f"Model successfully pushed to: {url}")
    return url


def timm_segmentation_from_hub(
    input_path: str,
    output_path: str,
    repo_id: str,
    window_size: int = 512,
    overlap: int = 256,
    batch_size: int = 4,
    device: Optional[str] = None,
    quiet: bool = False,
    token: Optional[str] = None,
    probability_path: Optional[str] = None,
    probability_threshold: Optional[float] = None,
    save_class_probabilities: bool = False,
    **kwargs: Any,
) -> None:
    """Perform semantic segmentation using a model from HuggingFace Hub.

    Downloads the model and config from the specified HuggingFace repository
    and runs sliding-window inference on the input GeoTIFF.

    Args:
        input_path (str): Path to input GeoTIFF file.
        output_path (str): Path to save output segmentation mask.
        repo_id (str): HuggingFace repository ID
            (e.g., 'giswqs/whu-building-unetplusplus-convnext-base').
        window_size (int): Size of sliding window for inference. Defaults to 512.
        overlap (int): Overlap between adjacent windows. Defaults to 256.
        batch_size (int): Batch size for inference. Defaults to 4.
        device (str, optional): Device to use ('cuda' or 'cpu').
            Auto-detected if None.
        quiet (bool): If True, suppress progress messages. Defaults to False.
        token (str, optional): HuggingFace API token. If None, uses
            logged-in token.
        probability_path (str, optional): Path to save probability map. If
            provided, the normalized class probabilities will be saved as a
            multi-band raster.
        probability_threshold (float, optional): Probability threshold for
            binary classification. Only valid when num_classes=2. Pixels with
            class 1 probability >= threshold are classified as 1, otherwise 0.
        save_class_probabilities (bool): If True and probability_path is
            provided, save individual per-class probability files in addition
            to the multi-band probability raster.
        **kwargs: Additional arguments passed to timm_semantic_segmentation.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        logger.error(
            "huggingface_hub is required. Install it with: pip install huggingface-hub"
        )
        return None

    import json

    # Download model and config from HuggingFace Hub
    if not quiet:
        logger.info(f"Downloading model from {repo_id}...")

    model_path = hf_hub_download(repo_id=repo_id, filename="model.pth", token=token)
    config_path = hf_hub_download(repo_id=repo_id, filename="config.json", token=token)

    # Load config
    with open(config_path) as f:
        config = json.load(f)

    if not quiet:
        logger.info(f"Model config: {config}")

    encoder_name = config.get("encoder_name", "resnet50")
    architecture = config.get("architecture", "unet")
    num_channels = config.get("num_channels", 3)
    num_classes = config.get("num_classes", 2)
    use_timm_model = config.get("use_timm_model", False)
    timm_model_name = config.get("timm_model_name", None)

    # Run inference using existing function
    timm_semantic_segmentation(
        input_path=input_path,
        output_path=output_path,
        model_path=model_path,
        encoder_name=encoder_name,
        architecture=architecture,
        num_channels=num_channels,
        num_classes=num_classes,
        window_size=window_size,
        overlap=overlap,
        batch_size=batch_size,
        device=device,
        quiet=quiet,
        use_timm_model=use_timm_model,
        timm_model_name=timm_model_name,
        probability_path=probability_path,
        probability_threshold=probability_threshold,
        save_class_probabilities=save_class_probabilities,
        **kwargs,
    )
