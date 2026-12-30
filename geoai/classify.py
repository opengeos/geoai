"""The module for training semantic segmentation models for classifying remote sensing imagery."""

import inspect
import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ._raster_profile import _mask_extension, _use_driver_for_output

if TYPE_CHECKING:
    from torchgeo.trainers import SemanticSegmentationTask

_logger = logging.getLogger(__name__)


def train_classifier(
    image_root: str,
    label_root: str,
    output_dir: str = "output",
    in_channels: int = 4,
    num_classes: int = 14,
    epochs: int = 20,
    img_size: int = 256,
    batch_size: int = 8,
    sample_size: int = 500,
    model: str = "unet",
    backbone: str = "resnet50",
    weights: bool = True,
    num_filters: int = 3,
    loss: str = "ce",
    class_weights: Optional[List[float]] = None,
    ignore_index: Optional[int] = None,
    lr: float = 0.001,
    patience: int = 10,
    freeze_backbone: bool = False,
    freeze_decoder: bool = False,
    transforms: Optional[Any] = None,
    use_augmentation: bool = False,
    seed: int = 42,
    train_val_test_split: tuple = (0.6, 0.2, 0.2),
    accelerator: str = "auto",
    devices: str = "auto",
    logger: Optional[Any] = None,
    callbacks: Optional[List[Any]] = None,
    log_every_n_steps: int = 10,
    use_distributed_sampler: bool = False,
    monitor_metric: str = "val_loss",
    mode: str = "min",
    save_top_k: int = 1,
    save_last: bool = True,
    checkpoint_filename: str = "best_model",
    checkpoint_path: Optional[str] = None,
    every_n_epochs: int = 1,
    **kwargs: Any,
) -> "SemanticSegmentationTask":
    """Train a semantic segmentation model on geospatial imagery.

    This function sets up datasets, model, trainer, and executes the training process
    for semantic segmentation tasks using geospatial data. It supports training
    from scratch or resuming from a checkpoint if available.

    Args:
        image_root (str): Path to directory containing imagery.
        label_root (str): Path to directory containing land cover labels.
        output_dir (str, optional): Directory to save model outputs and checkpoints.
            Defaults to "output".
        in_channels (int, optional): Number of input channels in the imagery.
            Defaults to 4.
        num_classes (int, optional): Number of classes in the segmentation task.
            Defaults to 14.
        epochs (int, optional): Number of training epochs. Defaults to 20.
        img_size (int, optional): Size of image patches for training. Defaults to 256.
        batch_size (int, optional): Batch size for training. Defaults to 8.
        sample_size (int, optional): Number of samples per epoch. Defaults to 500.
        model (str, optional): Model architecture to use. Defaults to "unet".
        backbone (str, optional): Backbone network for the model. Defaults to "resnet50".
        weights (bool, optional): Whether to use pretrained weights. Defaults to True.
        num_filters (int, optional): Number of filters for the model. Defaults to 3.
        loss (str, optional): Loss function to use ('ce', 'jaccard', or 'focal').
            Defaults to "ce".
        class_weights (list, optional): Class weights for loss function. Defaults to None.
        ignore_index (int, optional): Index to ignore in loss calculation. Defaults to None.
        lr (float, optional): Learning rate. Defaults to 0.001.
        patience (int, optional): Number of epochs with no improvement after which
            training will stop. Defaults to 10.
        freeze_backbone (bool, optional): Whether to freeze backbone. Defaults to False.
        freeze_decoder (bool, optional): Whether to freeze decoder. Defaults to False.
        transforms (callable, optional): Transforms to apply to the data. Defaults to None.
        use_augmentation (bool, optional): Whether to apply data augmentation.
            Defaults to False.
        seed (int, optional): Random seed for reproducibility. Defaults to 42.
        train_val_test_split (list, optional): Proportions for train/val/test split.
            Defaults to [0.6, 0.2, 0.2].
        accelerator (str, optional): Accelerator to use for training ('cpu', 'gpu', etc.).
            Defaults to "auto".
        devices (str, optional): Number of devices to use for training. Defaults to "auto".
        logger (object, optional): Logger for tracking training progress. Defaults to None.
        callbacks (list, optional): List of callbacks for the trainer. Defaults to None.
        log_every_n_steps (int, optional): Frequency of logging training progress.
            Defaults to 10.
        use_distributed_sampler (bool, optional): Whether to use distributed sampling.
            Defaults to False.
        monitor_metric (str, optional): Metric to monitor for saving best model.
            Defaults to "val_loss".
        mode (str, optional): Mode for monitoring metric ('min' or 'max').
            Use 'min' for losses and 'max' for metrics like accuracy.
            Defaults to "min".
        save_top_k (int, optional): Number of best models to save.
            Defaults to 1.
        save_last (bool, optional): Whether to save the model from the last epoch.
            Defaults to True.
        checkpoint_filename (str, optional): Filename pattern for saved checkpoints.
            Defaults to "best_model_{epoch:02d}_{val_loss:.4f}".
        checkpoint_path (str, optional): Path to a checkpoint file to resume training.
        every_n_epochs (int, optional): Save a checkpoint every N epochs.
            Defaults to 1.
        **kwargs: Additional keyword arguments to pass to the datasets.

    Returns:
        object: Trained SemanticSegmentationTask model.
    """
    import multiprocessing as mp
    import timeit

    import albumentations as A
    import lightning.pytorch as pl
    import torch
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from torch.utils.data import DataLoader
    from torchgeo.datamodules import GeoDataModule
    from torchgeo.datasets import RasterDataset, stack_samples
    from torchgeo.datasets.splits import random_bbox_assignment
    from torchgeo.samplers import (
        GridGeoSampler,
        RandomBatchGeoSampler,
        RandomGeoSampler,
    )
    from torchgeo.trainers import SemanticSegmentationTask

    from ._albu_compat import make_coarse_dropout, make_gauss_noise

    # Create a wrapper class for albumentations to work with TorchGeo format
    class AlbumentationsWrapper:
        def __init__(self, transform):
            self.transform = transform

        def __call__(self, sample):
            # Extract image and mask from TorchGeo sample format
            if "image" not in sample or "mask" not in sample:
                return sample

            image = sample["image"]
            mask = sample["mask"]

            # Albumentations expects channels last, but TorchGeo uses channels first
            # Convert (C, H, W) to (H, W, C) for image
            image_np = image.permute(1, 2, 0).numpy()
            mask_np = mask.squeeze(0).numpy() if mask.dim() > 2 else mask.numpy()

            # Apply transformation with named arguments
            transformed = self.transform(image=image_np, mask=mask_np)

            # Convert back to PyTorch tensors with channels first
            transformed_image = torch.from_numpy(transformed["image"]).permute(2, 0, 1)
            transformed_mask = torch.from_numpy(transformed["mask"]).unsqueeze(0)

            # Update the sample dictionary
            result = sample.copy()
            result["image"] = transformed_image
            result["mask"] = transformed_mask

            return result

    # Set up data augmentation if requested
    if use_augmentation:
        aug_transforms = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(
                    p=0.5, shift_limit=0.0625, scale_limit=0.1, rotate_limit=45
                ),
                A.RandomBrightnessContrast(
                    p=0.5, brightness_limit=0.2, contrast_limit=0.2
                ),
                A.GaussianBlur(p=0.3),
                make_gauss_noise(p=0.3),
                make_coarse_dropout(p=0.3, max_holes=8, max_height=32, max_width=32),
            ]
        )
        # Wrap the albumentations transforms
        transforms = AlbumentationsWrapper(aug_transforms)

    # # Set up device configuration
    # device, num_devices = (
    #     ("cuda", torch.cuda.device_count())
    #     if torch.cuda.is_available()
    #     else ("cpu", mp.cpu_count())
    # )
    workers = mp.cpu_count()
    # print(f"Running on {num_devices} {device}(s)")

    # Define datasets
    class ImageDatasetClass(RasterDataset):
        filename_glob = "*.tif"
        is_image = True
        separate_files = False

    class LabelDatasetClass(RasterDataset):
        filename_glob = "*.tif"
        is_image = False
        separate_files = False

    # Prepare output directory
    test_dir = os.path.join(output_dir, "models")
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)

    # Set up logger and checkpoint callback
    if logger is None:
        logger = CSVLogger(test_dir, name="lightning_logs")

    checkpoint_callback = None
    if callbacks is None:
        checkpoint_callback = ModelCheckpoint(
            dirpath=test_dir,
            filename=checkpoint_filename,
            save_top_k=save_top_k,
            monitor=monitor_metric,
            mode=mode,
            save_last=save_last,
            every_n_epochs=every_n_epochs,
            verbose=True,
        )
        callbacks = [checkpoint_callback]

    # Initialize the segmentation task
    task = SemanticSegmentationTask(
        model=model,
        backbone=backbone,
        weights=weights,
        in_channels=in_channels,
        num_classes=num_classes,
        num_filters=num_filters,
        loss=loss,
        class_weights=class_weights,
        ignore_index=ignore_index,
        lr=lr,
        patience=patience,
        freeze_backbone=freeze_backbone,
        freeze_decoder=freeze_decoder,
    )

    # Separate dataset kwargs from Lightning Trainer kwargs to avoid collisions
    trainer_sig = inspect.signature(pl.Trainer.__init__)
    trainer_params = set(trainer_sig.parameters.keys())
    dataset_sig_params = {}
    dataset_accepts_var_kw = False
    for ds_cls in (ImageDatasetClass, LabelDatasetClass):
        sig = inspect.signature(ds_cls.__init__)
        dataset_sig_params.update(sig.parameters)
        if any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            dataset_accepts_var_kw = True

    dataset_params = set(dataset_sig_params.keys()) - {"self", "args", "kwargs"}
    trainer_kwargs = {k: v for k, v in kwargs.items() if k in trainer_params}
    if dataset_accepts_var_kw:
        dataset_kwargs = {k: v for k, v in kwargs.items() if k not in trainer_params}
    else:
        dataset_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in dataset_params and k not in trainer_params
        }
    unknown_kwargs = (
        set(kwargs.keys()) - set(trainer_kwargs.keys()) - set(dataset_kwargs.keys())
    )
    if unknown_kwargs:
        _logger.warning(
            "Ignoring unrecognized keyword arguments in train_classifier: %s",
            sorted(unknown_kwargs),
        )

    # Set up trainer
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        max_epochs=epochs,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=log_every_n_steps,
        use_distributed_sampler=use_distributed_sampler,
        **trainer_kwargs,
    )

    # Load datasets
    if isinstance(image_root, RasterDataset):
        images = image_root
    else:
        images = ImageDatasetClass(paths=image_root, **dataset_kwargs)

    if isinstance(label_root, RasterDataset):
        labels = label_root
    else:
        labels = LabelDatasetClass(paths=label_root, **dataset_kwargs)

    # Create intersection dataset. Apply user-supplied deterministic transforms
    # across splits, but attach stochastic augmentation (use_augmentation=True)
    # only to self.train_dataset after splitting so val/test stay unaugmented.
    dataset = images & labels
    if transforms is not None and not use_augmentation:
        dataset.transforms = transforms

    # Define custom datamodule for training
    class CustomGeoDataModule(GeoDataModule):
        def setup(self, stage: str) -> None:
            """Set up datasets.

            Args:
                stage: Either 'fit', 'validate', 'test', or 'predict'.
            """
            self.dataset = self.dataset_class(**self.kwargs)

            generator = torch.Generator().manual_seed(seed)
            (
                self.train_dataset,
                self.val_dataset,
                self.test_dataset,
            ) = random_bbox_assignment(dataset, train_val_test_split, generator)

            if transforms is not None and use_augmentation:
                self.train_dataset.transforms = transforms

            if stage in ["fit"]:
                self.train_batch_sampler = RandomBatchGeoSampler(
                    self.train_dataset, self.patch_size, self.batch_size, self.length
                )
            if stage in ["fit", "validate"]:
                self.val_sampler = GridGeoSampler(
                    self.val_dataset, self.patch_size, self.patch_size
                )
            if stage in ["test"]:
                self.test_sampler = GridGeoSampler(
                    self.test_dataset, self.patch_size, self.patch_size
                )

    # Create datamodule
    datamodule = CustomGeoDataModule(
        dataset_class=type(dataset),
        batch_size=batch_size,
        patch_size=img_size,
        length=sample_size,
        num_workers=workers,
        dataset1=images,
        dataset2=labels,
        collate_fn=stack_samples,
    )

    # Start training timer
    start = timeit.default_timer()

    # Check for existing checkpoint
    if checkpoint_path is not None:
        checkpoint_file = os.path.abspath(checkpoint_path)
    else:
        checkpoint_file = os.path.join(test_dir, "last.ckpt")

    if os.path.isfile(checkpoint_file):
        _logger.info("Resuming training from previous checkpoint...")
        trainer.fit(model=task, datamodule=datamodule, ckpt_path=checkpoint_file)
    else:
        _logger.info("Starting training from scratch...")
        trainer.fit(
            model=task,
            datamodule=datamodule,
        )

    training_time = timeit.default_timer() - start
    _logger.info("The time taken to train was: %.2f seconds", training_time)

    if checkpoint_callback is not None:
        best_model_path = checkpoint_callback.best_model_path
        _logger.info("Best model saved at: %s", best_model_path)

    # Test the model
    trainer.test(model=task, datamodule=datamodule)

    return task


def _classify_image(
    image_path,
    model_path,
    output_path=None,
    chip_size=1024,
    batch_size=4,
    colormap=None,
    num_workers=2,
    **kwargs,
):
    """
    Classify a geospatial image using a trained semantic segmentation model. The version has
        tile edge artifacts.

    This function handles the full image classification pipeline:
    1. Loads the image and model
    2. Cuts the image into tiles/chips
    3. Makes predictions on each chip
    4. Georeferences each prediction
    5. Merges all predictions into a single georeferenced output

    Parameters:
        image_path (str): Path to the input GeoTIFF image.
        model_path (str): Path to the trained model checkpoint.
        output_path (str, optional): Path to save the output classified image.
                                    Defaults to "classified_output.tif".
        chip_size (int, optional): Size of chips for processing. Defaults to 1024.
        batch_size (int, optional): Batch size for inference. Defaults to 4.
        colormap (dict, optional): Colormap to apply to the output image.
                                    Defaults to None.
        num_workers (int, optional): Number of workers for DataLoader. Defaults to 2.
        **kwargs: Additional keyword arguments for DataLoader.

    Returns:
        str: Path to the saved classified image.
    """
    import timeit

    import numpy as np
    import rasterio
    import torch
    from rasterio.io import MemoryFile
    from rasterio.merge import merge
    from rasterio.transform import from_origin
    from torch.utils.data import DataLoader
    from torchgeo.datasets import RasterDataset, stack_samples
    from torchgeo.samplers import GridGeoSampler
    from torchgeo.trainers import SemanticSegmentationTask
    from .progress import tqdm

    # Set default output path if not provided
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = f"{base_name}_classified.tif"

    # Make sure output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load the model
    from .utils.device import get_device

    device = get_device()
    _logger.info("Loading model from %s...", model_path)
    task = SemanticSegmentationTask.load_from_checkpoint(
        model_path, map_location=device
    )
    task.model.eval()
    task.model.to(device)

    # Set up dataset and sampler
    _logger.info("Loading image from %s...", image_path)
    dataset = RasterDataset(paths=image_path)

    # Get the bounds and resolution of the dataset
    original_bounds = dataset.bounds
    pixel_size = dataset.res
    crs = dataset.crs.to_epsg()

    # Use a GridGeoSampler to sample the image in tiles
    sampler = GridGeoSampler(dataset, chip_size, chip_size)

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=stack_samples,
        num_workers=num_workers,
        **kwargs,
    )

    _logger.info("Processing image in %s batches...", len(dataloader))

    # Helper function to create in-memory geotiffs for chips
    def create_in_memory_geochip(predicted_chip, geotransform, crs):
        """Create in-memory georeferenced chips."""
        photometric = "MINISBLACK"

        # Ensure predicted_chip has shape (bands, height, width)
        if len(predicted_chip.shape) == 2:
            predicted_chip = predicted_chip[np.newaxis, :, :]

        memfile = MemoryFile()
        dataset = memfile.open(
            driver="GTiff",
            height=predicted_chip.shape[1],
            width=predicted_chip.shape[2],
            count=predicted_chip.shape[0],  # Number of bands
            dtype=np.uint8,
            crs=crs,
            transform=geotransform,
            photometric=photometric,
        )

        # Write all bands
        for band_idx in range(predicted_chip.shape[0]):
            dataset.write(
                predicted_chip[band_idx], band_idx + 1
            )  # Band indices are 1-based in rasterio

        return dataset

    # Helper function to clip to original bounds
    def clip_to_original_bounds(tif_path, original_bounds, colormap=None):
        """Clip a GeoTIFF to match original bounds."""
        with rasterio.open(tif_path) as src:
            # Create a window that matches the original bounds
            window = rasterio.windows.from_bounds(
                original_bounds.minx,
                original_bounds.miny,
                original_bounds.maxx,
                original_bounds.maxy,
                transform=src.transform,
            )

            # Read data within the window
            data = src.read(window=window)

            # Update the transform
            transform = rasterio.windows.transform(window, src.transform)

            # Create new metadata
            meta = src.meta.copy()
            meta.update(
                {
                    "height": window.height,
                    "width": window.width,
                    "transform": transform,
                    "compress": "deflate",
                }
            )

        # Write the clipped data to the same file
        with rasterio.open(tif_path, "w", **meta) as dst:
            dst.write(data)
            if isinstance(colormap, dict):
                dst.write_colormap(1, colormap)

    # Run inference on all chips
    start_time = timeit.default_timer()
    georref_chips_list = []

    # Progress bar for processing chips
    progress_bar = tqdm(total=len(dataloader), desc="Processing tiles", unit="batch")

    for batch in dataloader:
        # Get images and bounds
        images = batch["image"]
        bounds_list = batch["bounds"]

        # Normalize images
        images = images / 255.0

        # Make predictions
        with torch.no_grad():
            predictions = task.model.predict(images.to(device))
            predictions = torch.softmax(predictions, dim=1)
            predictions = torch.argmax(predictions, dim=1)

        # Process each prediction in the batch
        for i in range(len(predictions)):
            # Get the bounds for this chip
            bounds = bounds_list[i]

            # Create geotransform
            geotransform = from_origin(bounds.minx, bounds.maxy, pixel_size, pixel_size)

            # Convert prediction to numpy array
            pred = predictions[i].cpu().numpy().astype(np.uint8)
            if len(pred.shape) == 2:
                pred = pred[np.newaxis, :, :]

            # Create georeferenced chip
            georref_chips_list.append(create_in_memory_geochip(pred, geotransform, crs))

        # Update progress bar
        progress_bar.update(1)

    progress_bar.close()

    prediction_time = timeit.default_timer() - start_time
    _logger.info("Prediction complete in %.2f seconds", prediction_time)
    _logger.info("Produced %s georeferenced chips", len(georref_chips_list))

    # Merge all georeferenced chips into a single output
    _logger.info("Merging predictions...")
    merge_start = timeit.default_timer()

    # Merge the chips using Rasterio's merge function
    merged, merged_transform = merge(georref_chips_list)

    # Calculate the number of rows and columns for the merged output
    rows, cols = merged.shape[1], merged.shape[2]

    # Update the metadata of the merged dataset
    merged_metadata = georref_chips_list[0].meta
    merged_metadata.update(
        {"height": rows, "width": cols, "transform": merged_transform}
    )

    # Write the merged array to the output file
    with rasterio.open(output_path, "w", **merged_metadata) as dst:
        dst.write(merged)
        # if isinstance(colormap, dict):
        #     dst.write_colormap(1, colormap)

    # Clip to original bounds
    _logger.info("Clipping to original image bounds...")
    clip_to_original_bounds(output_path, original_bounds, colormap)

    # Close all chip datasets
    for chip in tqdm(georref_chips_list, desc="Cleaning up", unit="chip"):
        chip.close()

    merge_time = timeit.default_timer() - merge_start
    total_time = timeit.default_timer() - start_time

    _logger.info("Merge and save complete in %.2f seconds", merge_time)
    _logger.info("Total processing time: %.2f seconds", total_time)
    _logger.info("Successfully saved classified image to %s", output_path)

    return output_path


def _load_classification_task(
    model_path: str,
    device: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Load a TorchGeo semantic segmentation checkpoint onto the target device.

    Args:
        model_path: Path to the trained model checkpoint.
        device: Optional torch device. Auto-detected if None.

    Returns:
        Tuple of ``(task, device)`` with ``task.model`` in eval mode.
    """
    from torchgeo.trainers import SemanticSegmentationTask

    from .utils.device import get_device

    if device is None:
        device = get_device()
    _logger.info("Loading model from %s...", model_path)
    task = SemanticSegmentationTask.load_from_checkpoint(
        model_path, map_location=device
    )
    task.model.eval()
    task.model.to(device)
    return task, device


def classify_image(
    image_path: str,
    model_path: Optional[str] = None,
    output_path: Optional[str] = None,
    chip_size: int = 1024,
    overlap: int = 256,
    batch_size: int = 4,
    colormap: Optional[Dict] = None,
    task: Optional[Any] = None,
    device: Optional[Any] = None,
    **kwargs: Any,
) -> str:
    """
    Classify a geospatial image using a trained semantic segmentation model.

    This function handles the full image classification pipeline with special
    attention to edge handling:
    1. Process the image in a grid pattern with overlapping tiles
    2. Use central regions of tiles for interior parts
    3. Special handling for edges to ensure complete coverage
    4. Merge results into a single georeferenced output

    Parameters:
        image_path (str): Path to the input GeoTIFF image.
        model_path (str, optional): Path to the trained model checkpoint. Required
            when ``task`` is None; ignored when a pre-loaded ``task`` is supplied.
        output_path (str, optional): Path to save the output classified image.
                                    Defaults to "[input_name]_classified.tif".
        chip_size (int, optional): Size of chips for processing. Defaults to 1024.
        overlap (int, optional): Overlap size between adjacent tiles. Defaults to 256.
        batch_size (int, optional): Batch size for inference. Defaults to 4.
        colormap (dict, optional): Colormap to apply to the output image.
                                   Defaults to None.
        task (Any, optional): Pre-loaded SemanticSegmentationTask instance to reuse
            across multiple images without reloading weights from disk. When
            provided, ``model_path`` is not read.
        device (Any, optional): Compute device to run inference on. Auto-detected
            if None.
        **kwargs: Additional keyword arguments for DataLoader.

    Returns:
        str: Path to the saved classified image.
    """
    import timeit
    import warnings

    import rasterio
    import torch
    from rasterio.errors import NotGeoreferencedWarning

    # Disable specific GDAL/rasterio warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="rasterio._.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="rasterio")
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

    # Also suppress GDAL error reports
    import logging

    logging.getLogger("rasterio").setLevel(logging.ERROR)

    # Set default output path if not provided
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = f"{base_name}_classified.tif"

    # Make sure output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load the model if not provided by caller; always place reused tasks on device
    if task is None:
        if model_path is None:
            raise ValueError("Either model_path or task must be provided.")
        task, device = _load_classification_task(model_path, device=device)
    else:
        if device is None:
            from .utils.device import get_device

            device = get_device()
        task.model.eval()
        task.model.to(device)

    # Process the image using a modified tiling approach
    with rasterio.open(image_path) as src:
        # Get image dimensions and metadata
        height = src.height
        width = src.width
        profile = src.profile.copy()

        # Prepare output array for the final result
        output_image = np.zeros((height, width), dtype=np.uint8)
        confidence_map = np.zeros((height, width), dtype=np.float32)

        # Calculate number of tiles needed with overlap
        # Ensure we have tiles that specifically cover the edges
        effective_stride = chip_size - overlap

        # Calculate x positions ensuring leftmost and rightmost edges are covered
        x_positions = []
        # Always include the leftmost position
        x_positions.append(0)
        # Add regular grid positions
        for x in range(effective_stride, width - chip_size, effective_stride):
            x_positions.append(x)
        # Always include rightmost position that still fits
        if width > chip_size and x_positions[-1] + chip_size < width:
            x_positions.append(width - chip_size)

        # Calculate y positions ensuring top and bottom edges are covered
        y_positions = []
        # Always include the topmost position
        y_positions.append(0)
        # Add regular grid positions
        for y in range(effective_stride, height - chip_size, effective_stride):
            y_positions.append(y)
        # Always include bottommost position that still fits
        if height > chip_size and y_positions[-1] + chip_size < height:
            y_positions.append(height - chip_size)

        # Create list of all tile positions
        tile_positions = []
        for y in y_positions:
            for x in x_positions:
                y_end = min(y + chip_size, height)
                x_end = min(x + chip_size, width)
                tile_positions.append((y, x, y_end, x_end))

        # Print information about the tiling
        _logger.info(
            "Processing %s patches covering an image of size %sx%s...",
            len(tile_positions),
            height,
            width,
        )
        start_time = timeit.default_timer()

        # Process tiles in batches
        for batch_start in range(0, len(tile_positions), batch_size):
            batch_end = min(batch_start + batch_size, len(tile_positions))
            batch_positions = tile_positions[batch_start:batch_end]
            batch_data = []

            # Load data for current batch
            for y_start, x_start, y_end, x_end in batch_positions:
                # Calculate actual tile size
                actual_height = y_end - y_start
                actual_width = x_end - x_start

                # Read the tile data
                tile_data = src.read(window=((y_start, y_end), (x_start, x_end)))

                # Handle different sized tiles by padding if necessary
                if tile_data.shape[1] != chip_size or tile_data.shape[2] != chip_size:
                    padded_data = np.zeros(
                        (tile_data.shape[0], chip_size, chip_size),
                        dtype=tile_data.dtype,
                    )
                    padded_data[:, : tile_data.shape[1], : tile_data.shape[2]] = (
                        tile_data
                    )
                    tile_data = padded_data

                # Convert to tensor

                tile_tensor = torch.from_numpy(tile_data).float() / 255.0
                batch_data.append(tile_tensor)

            # Convert batch to tensor
            batch_tensor = torch.stack(batch_data)

            # Run inference
            with torch.no_grad():
                logits = task.model.predict(batch_tensor.to(device))
                probs = torch.softmax(logits, dim=1)
                confidence, predictions = torch.max(probs, dim=1)
                predictions = predictions.cpu().numpy()
                confidence = confidence.cpu().numpy()

            # Process each prediction
            for idx, (y_start, x_start, y_end, x_end) in enumerate(batch_positions):
                pred = predictions[idx]
                conf = confidence[idx]

                # Calculate actual tile size
                actual_height = y_end - y_start
                actual_width = x_end - x_start

                # Get the actual prediction (removing padding if needed)
                valid_pred = pred[:actual_height, :actual_width]
                valid_conf = conf[:actual_height, :actual_width]

                # Taper only interior tile edges facing neighboring tiles
                border = overlap // 2
                wx = np.ones(actual_width, dtype=np.float32)
                wy = np.ones(actual_height, dtype=np.float32)
                if border > 0:
                    ramp = np.arange(1, border + 1, dtype=np.float32) / (border + 1)
                    if x_start > 0 and actual_width >= border:
                        wx[:border] = np.minimum(wx[:border], ramp)
                    if x_end < width and actual_width >= border:
                        wx[actual_width - border :] = np.minimum(
                            wx[actual_width - border :], ramp[::-1]
                        )
                    if y_start > 0 and actual_height >= border:
                        wy[:border] = np.minimum(wy[:border], ramp)
                    if y_end < height and actual_height >= border:
                        wy[actual_height - border :] = np.minimum(
                            wy[actual_height - border :], ramp[::-1]
                        )
                weight_mask = wy[:, np.newaxis] * wx[np.newaxis, :]

                # Combine with prediction confidence
                final_weight = weight_mask * valid_conf

                # Update the output image based on confidence
                current_conf = confidence_map[y_start:y_end, x_start:x_end]
                update_mask = final_weight > current_conf

                if np.any(update_mask):
                    # Update only pixels where this prediction has higher confidence
                    output_image[y_start:y_end, x_start:x_end][update_mask] = (
                        valid_pred[update_mask]
                    )
                    confidence_map[y_start:y_end, x_start:x_end][update_mask] = (
                        final_weight[update_mask]
                    )

        # Update profile for output
        _use_driver_for_output(profile, output_path)
        profile.update({"count": 1, "dtype": "uint8", "nodata": 0})

        # Save the result
        _logger.info("Saving classified image to %s...", output_path)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(output_image[np.newaxis, :, :])
            if isinstance(colormap, dict):
                dst.write_colormap(1, colormap)

        # Calculate timing
        total_time = timeit.default_timer() - start_time
        _logger.info("Total processing time: %.2f seconds", total_time)
        _logger.info("Successfully saved classified image to %s", output_path)

    return output_path


def classify_images(
    image_paths: Union[str, List[str]],
    model_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    chip_size: int = 1024,
    batch_size: int = 4,
    colormap: Optional[Dict] = None,
    file_extension: str = ".tif",
    task: Optional[Any] = None,
    device: Optional[Any] = None,
    **kwargs: Any,
) -> List[str]:
    """
    Classify multiple geospatial images using a trained semantic segmentation model.

    This function accepts either a list of image paths or a directory containing images,
    loads the checkpoint once outside the per-image loop (failing fast if the model
    checkpoint cannot be loaded), and applies classify_image to each image, saving the
    results in the specified output directory. When no input images are provided or
    matched, it returns an empty list without creating an output directory or loading
    the model.

    Parameters:
        image_paths (str or list): Either a directory path containing images or a list
            of paths to input GeoTIFF images.
        model_path (str): Path to the trained model checkpoint.
        output_dir (str, optional): Directory to save the output classified images.
            Defaults to None (same directory as input images for a list, or a new
            "classified" subdirectory for a directory input).
        chip_size (int, optional): Size of chips for processing. Defaults to 1024.
        batch_size (int, optional): Batch size for inference. Defaults to 4.
        colormap (dict, optional): Colormap to apply to the output images.
            Defaults to None.
        file_extension (str, optional): File extension to filter by when image_paths
            is a directory. Also the extension of the outputs, except that
            VRT, JPEG and JPEG 2000 give ".tif". Defaults to ".tif".
        task (Any, optional): Pre-loaded SemanticSegmentationTask instance to reuse
            across all images without reloading weights from disk.
        device (Any, optional): Compute device for inference. Auto-detected if None.
        **kwargs: Additional keyword arguments for the classify_image function.

    Returns:
        list: List of paths to the saved classified images.
    """
    # Import required libraries
    import glob

    from .progress import tqdm

    # Process directory input
    if isinstance(image_paths, str) and os.path.isdir(image_paths):
        # Set default output directory if not provided
        if output_dir is None:
            output_dir = os.path.join(image_paths, "classified")

        # Get all images with the specified extension
        image_path_list = glob.glob(os.path.join(image_paths, f"*{file_extension}"))

        # Check if any images were found
        if not image_path_list:
            _logger.warning(
                "No files with extension '%s' found in %s",
                file_extension,
                image_paths,
            )
            return []

        _logger.info(
            "Found %s images in directory %s", len(image_path_list), image_paths
        )

    # Process list input
    elif isinstance(image_paths, list):
        image_path_list = image_paths

        # Set default output directory if not provided
        if output_dir is None and len(image_path_list) > 0:
            output_dir = os.path.dirname(image_path_list[0])

    # Invalid input
    else:
        raise ValueError(
            "image_paths must be either a directory path or a list of file paths"
        )

    if not image_path_list:
        return []

    # Create output directory if it doesn't exist
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load model once outside the per-image loop and reuse across all images
    if task is None:
        if model_path is None:
            raise ValueError("Either model_path or task must be provided.")
        task, device = _load_classification_task(model_path, device=device)

    classified_image_paths = []

    # Create progress bar
    for image_path in tqdm(image_path_list, desc="Classifying images", unit="image"):
        try:
            # Get just the filename without extension
            base_filename = os.path.splitext(os.path.basename(image_path))[0]

            # Create output path within output_dir
            output_path = os.path.join(
                output_dir,
                f"{base_filename}_classified{_mask_extension(file_extension)}",
            )

            # Perform classification reusing the pre-loaded model
            classified_image_path = classify_image(
                image_path,
                model_path=None,
                output_path=output_path,
                chip_size=chip_size,
                batch_size=batch_size,
                colormap=colormap,
                task=task,
                device=device,
                **kwargs,
            )
            classified_image_paths.append(classified_image_path)
        except (RuntimeError, OSError, ValueError) as e:
            _logger.error("Error processing %s: %s", image_path, str(e))

    _logger.info(
        "Classification complete. Processed %s images successfully.",
        len(classified_image_paths),
    )
    return classified_image_paths
