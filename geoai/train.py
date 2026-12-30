import glob
import logging
import math
import os
import platform
import random
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
import torch.utils.data
import torchvision
from PIL import Image
from rasterio.windows import Window
from skimage import measure
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
    fcos_resnet50_fpn,
    maskrcnn_resnet50_fpn,
    retinanet_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from .progress import tqdm
from .utils import download_model_from_hf, get_device

logger = logging.getLogger(__name__)

# Additional imports for semantic segmentation
try:
    import segmentation_models_pytorch as smp
    from torch.nn import functional as F

    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False

# Additional imports for Lightly Train
try:
    import lightly_train

    LIGHTLY_TRAIN_AVAILABLE = True
except ImportError:
    LIGHTLY_TRAIN_AVAILABLE = False


def _validate_training_paths(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    input_format: str = "directory",
) -> None:
    """Validate training input paths before starting training.

    Checks that directories/files exist, are the correct type, and are readable.
    On Windows, retries on PermissionError to handle transient file locks from
    antivirus or indexing services.

    Args:
        images_dir: Directory containing training images.
        labels_dir: Directory containing labels (or path to COCO JSON).
        output_dir: Directory for saving model outputs.
        input_format: One of 'directory', 'coco', 'coco_detection', 'yolo'.

    Raises:
        FileNotFoundError: If a required path does not exist or is the wrong type.
        PermissionError: If a required path cannot be read.
    """
    fmt = input_format.lower()

    # --- images_dir ---
    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"Images path is not a directory: {images_dir}")
    _check_readable(images_dir)

    # --- labels_dir (format-dependent) ---
    if fmt in ("coco", "coco_detection"):
        if not os.path.exists(labels_dir):
            raise FileNotFoundError(f"COCO annotations file not found: {labels_dir}")
        if not os.path.isfile(labels_dir):
            raise FileNotFoundError(
                f"COCO annotations path is not a file: {labels_dir}. "
                "For COCO format, labels should point to a JSON file "
                "(e.g., instances.json)."
            )
        _check_readable(labels_dir)
    elif fmt == "yolo":
        yolo_images = os.path.join(images_dir, "images")
        yolo_labels = os.path.join(images_dir, "labels")
        if not os.path.isdir(yolo_images):
            raise FileNotFoundError(
                f"YOLO images subdirectory not found: {yolo_images}. "
                "YOLO format requires 'images/' and 'labels/' subdirectories."
            )
        if not os.path.isdir(yolo_labels):
            raise FileNotFoundError(
                f"YOLO labels subdirectory not found: {yolo_labels}. "
                "YOLO format requires 'images/' and 'labels/' subdirectories."
            )
        _check_readable(yolo_images)
        _check_readable(yolo_labels)
    else:
        # directory format
        if not os.path.exists(labels_dir):
            raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
        if not os.path.isdir(labels_dir):
            raise FileNotFoundError(f"Labels path is not a directory: {labels_dir}")
        _check_readable(labels_dir)

    # --- output_dir ---
    abs_output_dir = os.path.abspath(output_dir)
    if os.path.exists(abs_output_dir) and not os.path.isdir(abs_output_dir):
        raise NotADirectoryError(
            f"Output path exists and is not a directory: {output_dir}"
        )
    try:
        os.makedirs(abs_output_dir, exist_ok=True)
    except PermissionError:
        raise PermissionError(
            f"Cannot create output directory (permission denied): {output_dir}"
        )
    except OSError as e:
        raise OSError(f"Failed to create output directory '{output_dir}': {e}") from e


def _check_readable(path: str, max_retries: int = 3, retry_delay: float = 1.0) -> None:
    """Verify a path is readable, with retry on Windows for transient locks.

    On Windows, antivirus scanners and file indexing services can briefly lock
    newly created directories, causing PermissionError on os.listdir().  This
    helper retries a few times before giving up.

    Args:
        path: File or directory path to check.
        max_retries: Number of retry attempts on PermissionError (Windows only).
        retry_delay: Seconds to wait between retries.

    Raises:
        PermissionError: If the path is not readable after all retries.
    """
    is_dir = os.path.isdir(path)
    attempts = max_retries if platform.system() == "Windows" else 1

    for attempt in range(attempts):
        try:
            if is_dir:
                os.listdir(path)
            else:
                with open(path, "rb") as f:
                    f.read(1)
            return
        except PermissionError:
            if attempt < attempts - 1:
                logger.warning(
                    "Permission denied reading %s (attempt %d/%d), retrying...",
                    path,
                    attempt + 1,
                    attempts,
                )
                time.sleep(retry_delay)
            else:
                hint = ""
                if platform.system() == "Windows":
                    hint = (
                        " This may be caused by Windows Defender, file indexing, "
                        "or another process holding a lock. Try: (1) waiting a "
                        "few seconds and retrying, (2) excluding the directory "
                        "from antivirus scanning, (3) running QGIS as "
                        "administrator."
                    )
                raise PermissionError(f"Cannot read {path} (permission denied).{hint}")


def parse_coco_annotations(
    coco_json_path: str, images_dir: str, labels_dir: str
) -> Tuple[List[str], List[str]]:
    """
    Parse COCO format annotations and return lists of image and label paths.

    Args:
        coco_json_path (str): Path to COCO annotations JSON file (instances.json).
        images_dir (str): Directory containing image files.
        labels_dir (str): Directory containing label mask files.

    Returns:
        Tuple[List[str], List[str]]: Lists of image paths and corresponding label paths.
    """
    import json

    with open(coco_json_path, "r") as f:
        coco_data = json.load(f)

    # Create mapping from image_id to filename
    image_files = []
    label_files = []

    for img_info in coco_data["images"]:
        img_filename = img_info["file_name"]
        img_path = os.path.join(images_dir, img_filename)

        # Derive label filename (same as image filename)
        label_path = os.path.join(labels_dir, img_filename)

        if os.path.exists(img_path) and os.path.exists(label_path):
            image_files.append(img_path)
            label_files.append(label_path)

    return image_files, label_files


def parse_yolo_annotations(
    data_dir: str, images_subdir: str = "images", labels_subdir: str = "labels"
) -> Tuple[List[str], List[str]]:
    """
    Parse YOLO format annotations and return lists of image and label paths.

    YOLO format structure:
    - data_dir/images/: Contains image files (.tif, .png, .jpg)
    - data_dir/labels/: Contains label masks (.tif, .png) and YOLO .txt files
    - data_dir/classes.txt: Class names (one per line)

    Args:
        data_dir (str): Root directory containing YOLO-format data.
        images_subdir (str): Subdirectory name for images. Defaults to 'images'.
        labels_subdir (str): Subdirectory name for labels. Defaults to 'labels'.

    Returns:
        Tuple[List[str], List[str]]: Lists of image paths and corresponding label paths.
    """
    images_dir = os.path.join(data_dir, images_subdir)
    labels_dir = os.path.join(data_dir, labels_subdir)

    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not os.path.exists(labels_dir):
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    # Get all image files
    image_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    image_files = []
    label_files = []

    for img_file in os.listdir(images_dir):
        if img_file.lower().endswith(image_extensions):
            img_path = os.path.join(images_dir, img_file)

            # Find corresponding label mask (same filename)
            label_path = os.path.join(labels_dir, img_file)

            if os.path.exists(label_path):
                image_files.append(img_path)
                label_files.append(label_path)

    return sorted(image_files), sorted(label_files)


from geoai._raster_profile import _clear_predicted_nodata
from geoai._torch_io import _clear_incompatible_nodata, _safe_torch_load


def _compute_window_weight(
    h: int,
    w: int,
    y_pos: int,
    x_pos: int,
    height: int,
    width: int,
    overlap: int,
    min_weight: float = 0.1,
) -> np.ndarray:
    """Compute blending weights that taper only sides facing another window."""
    if overlap <= 1:
        return np.ones((h, w), dtype=np.float32)

    half_overlap = overlap / 2.0
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    full = np.full((h, w), half_overlap, dtype=np.float32)

    dist_from_left = x_grid.astype(np.float32) if x_pos > 0 else full
    dist_from_right = (
        (w - x_grid - 1).astype(np.float32) if (x_pos + w) < width else full
    )
    dist_from_top = y_grid.astype(np.float32) if y_pos > 0 else full
    dist_from_bottom = (
        (h - y_grid - 1).astype(np.float32) if (y_pos + h) < height else full
    )

    edge_distance = np.minimum.reduce(
        [dist_from_left, dist_from_right, dist_from_top, dist_from_bottom]
    )
    edge_distance = np.minimum(edge_distance, half_overlap)
    return np.maximum(edge_distance / half_overlap, min_weight).astype(np.float32)


DETECTION_MODELS = {
    "fasterrcnn_resnet50_fpn_v2",
    "fasterrcnn_mobilenet_v3_large_fpn",
    "retinanet_resnet50_fpn_v2",
    "fcos_resnet50_fpn",
    "maskrcnn_resnet50_fpn",
}


def model_has_masks(model_name: str) -> bool:
    """Check whether a detection model produces instance masks.

    Args:
        model_name (str): Name of the detection model.

    Returns:
        bool: True if the model outputs instance masks (Mask R-CNN).
    """
    return model_name == "maskrcnn_resnet50_fpn"


def _adjust_backbone_channels(
    model: torch.nn.Module, model_name: str, num_channels: int
) -> None:
    """Modify the backbone's first conv layer to accept a different number of input channels.

    Args:
        model: The detection model.
        model_name: Name used to locate the first conv layer.
        num_channels: Desired number of input channels.
    """
    if num_channels == 3:
        return

    if num_channels < 3:
        raise ValueError(f"num_channels must be at least 3, got {num_channels}")

    # Locate first conv layer based on architecture
    if "mobilenet" in model_name:
        original_layer = model.backbone.body["0"][0]
        parent = model.backbone.body["0"]
        attr = 0
    else:
        # ResNet-based (fasterrcnn_resnet50, retinanet, fcos, maskrcnn)
        original_layer = model.backbone.body.conv1
        parent = model.backbone.body
        attr = "conv1"

    new_layer = torch.nn.Conv2d(
        num_channels,
        original_layer.out_channels,
        kernel_size=original_layer.kernel_size,
        stride=original_layer.stride,
        padding=original_layer.padding,
        bias=original_layer.bias is not None,
    )

    with torch.no_grad():
        min_ch = min(3, num_channels)
        new_layer.weight[:, :min_ch, :, :] = original_layer.weight[:, :min_ch, :, :]
        if num_channels > 3:
            mean_weight = original_layer.weight.mean(dim=1, keepdim=True)
            for i in range(3, num_channels):
                new_layer.weight[:, i : i + 1, :, :] = mean_weight
        if original_layer.bias is not None:
            new_layer.bias = original_layer.bias

    if isinstance(attr, int):
        parent[attr] = new_layer
    else:
        setattr(parent, attr, new_layer)

    # Also update transform normalization stats
    transform = model.transform
    rgb_mean = [0.485, 0.456, 0.406]
    rgb_std = [0.229, 0.224, 0.225]
    mean_of_means = sum(rgb_mean) / len(rgb_mean)
    mean_of_stds = sum(rgb_std) / len(rgb_std)
    transform.image_mean = rgb_mean + [mean_of_means] * (num_channels - 3)
    transform.image_std = rgb_std + [mean_of_stds] * (num_channels - 3)


def get_detection_model(
    model_name: str = "fasterrcnn_resnet50_fpn_v2",
    num_classes: int = 2,
    num_channels: int = 3,
    pretrained: bool = True,
) -> torch.nn.Module:
    """Create a detection model from the supported torchvision architectures.

    Supports Faster R-CNN (ResNet-50 v2, MobileNet v3), RetinaNet, FCOS,
    and Mask R-CNN. The classification head is replaced to match
    ``num_classes`` and the backbone is adjusted for ``num_channels``.

    Args:
        model_name (str): One of the names in :data:`DETECTION_MODELS`.
            Defaults to ``"fasterrcnn_resnet50_fpn_v2"``.
        num_classes (int): Number of output classes including background.
        num_channels (int): Number of input image channels.
        pretrained (bool): Whether to load pretrained weights.

    Returns:
        torch.nn.Module: The detection model with adjusted heads.

    Raises:
        ValueError: If ``model_name`` is not in :data:`DETECTION_MODELS`.
    """
    if model_name not in DETECTION_MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. " f"Supported: {sorted(DETECTION_MODELS)}"
        )

    # Mask R-CNN: delegate to existing function
    if model_name == "maskrcnn_resnet50_fpn":
        return get_instance_segmentation_model(num_classes, num_channels, pretrained)

    # Build model constructors
    constructors = {
        "fasterrcnn_resnet50_fpn_v2": (
            fasterrcnn_resnet50_fpn_v2,
            "FasterRCNN_ResNet50_FPN_V2_Weights",
        ),
        "fasterrcnn_mobilenet_v3_large_fpn": (
            fasterrcnn_mobilenet_v3_large_fpn,
            "FasterRCNN_MobileNet_V3_Large_FPN_Weights",
        ),
        "retinanet_resnet50_fpn_v2": (
            retinanet_resnet50_fpn_v2,
            "RetinaNet_ResNet50_FPN_V2_Weights",
        ),
        "fcos_resnet50_fpn": (
            fcos_resnet50_fpn,
            "FCOS_ResNet50_FPN_Weights",
        ),
    }

    constructor, weights_name = constructors[model_name]
    weights = (
        getattr(torchvision.models.detection, weights_name).DEFAULT
        if pretrained
        else None
    )
    model = constructor(weights=weights)

    # Replace classification head for the target num_classes
    if model_name.startswith("fasterrcnn"):
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    elif model_name in ("retinanet_resnet50_fpn_v2", "fcos_resnet50_fpn"):
        # Replace cls_logits layer preserving spatial kernel and anchor count
        old_cls = model.head.classification_head.cls_logits
        num_anchors = old_cls.out_channels // model.head.classification_head.num_classes
        model.head.classification_head.num_classes = num_classes
        model.head.classification_head.cls_logits = torch.nn.Conv2d(
            old_cls.in_channels,
            num_anchors * num_classes,
            kernel_size=old_cls.kernel_size,
            stride=old_cls.stride,
            padding=old_cls.padding,
        )

    # Adjust backbone for non-RGB input
    _adjust_backbone_channels(model, model_name, num_channels)

    return model


def get_instance_segmentation_model(
    num_classes: int = 2, num_channels: int = 3, pretrained: bool = True
) -> torch.nn.Module:
    """
    Get Mask R-CNN model with custom input channels and output classes.

    Args:
        num_classes (int): Number of output classes (including background).
        num_channels (int): Number of input channels (3 for RGB, 4 for RGBN).
        pretrained (bool): Whether to use pretrained backbone.

    Returns:
        torch.nn.Module: Mask R-CNN model with specified input channels and output classes.

    Raises:
        ValueError: If num_channels is less than 3.
    """
    # Validate num_channels
    if num_channels < 3:
        raise ValueError("num_channels must be at least 3")

    # Load pre-trained model
    model = maskrcnn_resnet50_fpn(
        pretrained=pretrained,
        progress=True,
        weights=(
            torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            if pretrained
            else None
        ),
    )

    # Modify transform if num_channels is different from 3
    if num_channels != 3:
        # Get the transform
        transform = model.transform

        # Default values are [0.485, 0.456, 0.406] and [0.229, 0.224, 0.225]
        # Calculate means and stds for additional channels
        rgb_mean = [0.485, 0.456, 0.406]
        rgb_std = [0.229, 0.224, 0.225]

        # Extend them to num_channels (use the mean value for additional channels)
        mean_of_means = sum(rgb_mean) / len(rgb_mean)
        mean_of_stds = sum(rgb_std) / len(rgb_std)

        # Create new lists with appropriate length
        transform.image_mean = rgb_mean + [mean_of_means] * (num_channels - 3)
        transform.image_std = rgb_std + [mean_of_stds] * (num_channels - 3)

    # Get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    # Replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Get number of input features for mask classifier
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256

    # Replace mask predictor with a new one
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, hidden_layer, num_classes
    )

    # Modify the first layer if num_channels is different from 3
    if num_channels != 3:
        original_layer = model.backbone.body.conv1
        model.backbone.body.conv1 = torch.nn.Conv2d(
            num_channels,
            original_layer.out_channels,
            kernel_size=original_layer.kernel_size,
            stride=original_layer.stride,
            padding=original_layer.padding,
            bias=original_layer.bias is not None,
        )

        # Copy weights from the original 3 channels to the new layer
        with torch.no_grad():
            # Copy the weights for the first 3 channels
            model.backbone.body.conv1.weight[:, :3, :, :] = original_layer.weight

            # Initialize additional channels with the mean of the first 3 channels
            mean_weight = original_layer.weight.mean(dim=1, keepdim=True)
            for i in range(3, num_channels):
                model.backbone.body.conv1.weight[:, i : i + 1, :, :] = mean_weight

            # Copy bias if it exists
            if original_layer.bias is not None:
                model.backbone.body.conv1.bias = original_layer.bias

    return model


class ObjectDetectionDataset(Dataset):
    """Dataset for object detection from GeoTIFF images and labels."""

    def __init__(
        self,
        image_paths: List[str],
        label_paths: List[str],
        transforms: Optional[Callable] = None,
        num_channels: Optional[int] = None,
        instance_labels: bool = False,
        multiclass: bool = False,
    ) -> None:
        """
        Initialize dataset.

        Args:
            image_paths (list): List of paths to image GeoTIFF files.
            label_paths (list): List of paths to label GeoTIFF files.
            transforms (callable, optional): Transformations to apply to images and masks.
            num_channels (int, optional): Number of channels to use from images. If None,
                auto-detected from the first image.
            instance_labels (bool): If True, treat label mask pixel values as
                pre-assigned instance IDs instead of running connected-component
                labeling.  Use this when label masks already encode unique
                integers per object (e.g., Fields of The World dataset).
                Defaults to False.
            multiclass (bool): If True, read class labels from the label
                mask pixel values instead of assigning every instance to
                class ``1``. Connected-component labeling is run *per class
                value* so that adjacent regions of different classes are
                not merged into a single instance. Use this when training
                a multi-class Mask R-CNN with ``num_classes > 2`` where
                pixel values encode class IDs (1..N, with 0 reserved for
                background). Cannot be combined with ``instance_labels``
                (which uses the same raster to encode instance IDs).
                Defaults to False for backward compatibility with binary
                training.
        """
        if multiclass and instance_labels:
            raise ValueError(
                "multiclass=True is incompatible with instance_labels=True: "
                "when label pixel values encode pre-assigned instance IDs, "
                "there is no reliable way to also recover class IDs from "
                "the same raster. Use separate class and instance rasters, "
                "or disable one of the options."
            )

        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transforms = transforms
        self.instance_labels = instance_labels
        self.multiclass = multiclass

        # Auto-detect the number of channels if not specified
        if num_channels is None:
            with rasterio.open(self.image_paths[0]) as src:
                self.num_channels = src.count
        else:
            self.num_channels = num_channels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Load image
        with rasterio.open(self.image_paths[idx]) as src:
            # Read as [C, H, W] format
            image = src.read().astype(np.float32)

            # Normalize image to [0, 1] range
            image = image / 255.0

            # Handle different number of channels
            if image.shape[0] > self.num_channels:
                image = image[
                    : self.num_channels
                ]  # Keep only first 4 bands if more exist
            elif image.shape[0] < self.num_channels:
                # Pad with zeros if less than 4 bands
                padded = np.zeros(
                    (self.num_channels, image.shape[1], image.shape[2]),
                    dtype=np.float32,
                )
                padded[: image.shape[0]] = image
                image = padded

            # Convert to CHW tensor
            image = torch.as_tensor(image, dtype=torch.float32)

        # Load label mask
        with rasterio.open(self.label_paths[idx]) as src:
            label_mask = src.read(1)

        # Build an iterable of (labeled_mask, instance_id, class_label)
        # triples so the rest of the loop can stay shape-agnostic across
        # the three extraction modes (instance_labels, multiclass, binary).
        if self.instance_labels:
            # Use pre-assigned instance IDs directly (e.g., FTW dataset).
            # Always single-class in this mode (multiclass+instance_labels
            # combination is rejected in __init__).
            unique_ids = np.unique(label_mask)
            unique_ids = unique_ids[unique_ids > 0]
            instance_sources = [(label_mask, int(i), 1) for i in unique_ids]
        elif self.multiclass:
            # Run connected components *per class* so that touching regions
            # of different classes are not merged into a single instance.
            class_values = np.unique(label_mask)
            class_values = class_values[class_values > 0]
            instance_sources = []
            for cls in class_values:
                cls_int = int(cls)
                cls_mask = (label_mask == cls).astype(np.uint8)
                cls_labeled, n_cls = measure.label(
                    cls_mask, return_num=True, connectivity=2
                )
                for inst_id in range(1, n_cls + 1):
                    instance_sources.append((cls_labeled, inst_id, cls_int))
        else:
            # Binary foreground: all instances share class label 1.
            binary_mask = (label_mask > 0).astype(np.uint8)
            labeled_mask, num_instances = measure.label(
                binary_mask, return_num=True, connectivity=2
            )
            instance_sources = [
                (labeled_mask, i, 1) for i in range(1, num_instances + 1)
            ]

        # Create list to hold masks for each object instance
        masks = []
        boxes = []
        labels = []

        for src_mask, i, class_label in instance_sources:
            # Create mask for this instance
            instance_mask = (src_mask == i).astype(np.uint8)

            # Calculate area and filter out tiny instances (noise)
            area = instance_mask.sum()
            if area < 10:  # Minimum area threshold
                continue

            # Find bounding box coordinates
            pos = np.where(instance_mask)
            if len(pos[0]) == 0:  # Skip if mask is empty
                continue

            xmin = np.min(pos[1])
            xmax = np.max(pos[1])
            ymin = np.min(pos[0])
            ymax = np.max(pos[0])

            # Skip invalid boxes
            if xmax <= xmin or ymax <= ymin:
                continue

            # Add small padding to ensure the mask is within the box
            xmin = max(0, xmin - 1)
            ymin = max(0, ymin - 1)
            xmax = min(label_mask.shape[1] - 1, xmax + 1)
            ymax = min(label_mask.shape[0] - 1, ymax + 1)

            boxes.append([xmin, ymin, xmax, ymax])
            masks.append(instance_mask)
            labels.append(class_label)

        # Handle case with no valid instances
        if len(boxes) == 0:
            # Create a dummy target with minimal required fields
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0), dtype=torch.int64),
                "masks": torch.zeros(
                    (0, label_mask.shape[0], label_mask.shape[1]), dtype=torch.uint8
                ),
                "image_id": torch.tensor([idx]),
                "area": torch.zeros((0), dtype=torch.float32),
                "iscrowd": torch.zeros((0), dtype=torch.int64),
            }
        else:
            # Convert to tensors
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.array(masks), dtype=torch.uint8)

            # Calculate area of boxes
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])

            # Prepare target dictionary
            target = {
                "boxes": boxes,
                "labels": labels,
                "masks": masks,
                "image_id": torch.tensor([idx]),
                "area": area,
                "iscrowd": torch.zeros_like(labels),  # Assume no crowd instances
            }

        # Apply transforms if specified
        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


class COCODetectionDataset(Dataset):
    """Dataset for multi-class object detection from COCO-format annotations.

    Reads images (JPEG/PNG/GeoTIFF) and loads instance masks and class labels
    from a COCO-format JSON annotation file. Supports multi-class labels
    unlike ObjectDetectionDataset which only produces binary masks.

    Args:
        coco_json_path (str): Path to COCO annotations JSON file.
        images_dir (str): Directory containing image files.
        image_ids (list, optional): Subset of image IDs to use. If None, uses all.
        category_mapping (dict, optional): Mapping from COCO category_id to
            contiguous class labels (1-indexed, 0 is background). If None,
            auto-generated from the annotations file.
        transforms (callable, optional): Transforms to apply to images and targets.
        num_channels (int, optional): Number of image channels. Auto-detected if None.
        min_area (int): Minimum instance area in pixels. Defaults to 10.
    """

    def __init__(
        self,
        coco_json_path: str,
        images_dir: str,
        image_ids: Optional[List[int]] = None,
        category_mapping: Optional[Dict[int, int]] = None,
        transforms: Optional[Callable] = None,
        num_channels: Optional[int] = None,
        min_area: int = 10,
        compute_masks: bool = True,
    ) -> None:
        """Initialize COCO detection dataset.

        Args:
            coco_json_path (str): Path to COCO annotations JSON file.
            images_dir (str): Directory containing image files.
            image_ids (list, optional): Subset of image IDs to use. If None,
                uses all images that have annotations.
            category_mapping (dict, optional): Mapping from COCO category_id to
                contiguous class labels (1-indexed). If None, auto-generated.
            transforms (callable, optional): Transforms to apply.
            num_channels (int, optional): Number of channels. Auto-detected if None.
            min_area (int): Minimum instance area in pixels. Defaults to 10.
            compute_masks (bool): Whether to decode instance segmentation
                masks. Set to False for bbox-only detection models to speed
                up data loading. Defaults to True.
        """
        import json

        self.images_dir = images_dir
        self.transforms = transforms
        self.min_area = min_area
        self.compute_masks = compute_masks

        # Load COCO annotations
        with open(coco_json_path, "r") as f:
            coco_data = json.load(f)

        # Build category mapping
        categories = coco_data.get("categories", [])
        if category_mapping is not None:
            self.category_mapping = category_mapping
        else:
            # Auto-generate contiguous mapping: category_id -> 1, 2, 3, ...
            sorted_cats = sorted(categories, key=lambda c: c["id"])
            self.category_mapping = {
                cat["id"]: idx + 1 for idx, cat in enumerate(sorted_cats)
            }

        self.class_names = ["background"] + [
            cat["name"] for cat in sorted(categories, key=lambda c: c["id"])
        ]
        self.num_classes = len(self.class_names)

        # Build image info lookup
        image_info_map = {img["id"]: img for img in coco_data["images"]}

        # Build annotations grouped by image_id
        annotations_by_image = {}
        for ann in coco_data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id not in annotations_by_image:
                annotations_by_image[img_id] = []
            annotations_by_image[img_id].append(ann)

        # Filter to requested image_ids or all images with annotations.
        # By default, only images that have at least one annotation are
        # included.  Pass explicit image_ids to include negatives.
        if image_ids is not None:
            valid_ids = [img_id for img_id in image_ids if img_id in image_info_map]
        else:
            valid_ids = [
                img_id for img_id in image_info_map if img_id in annotations_by_image
            ]

        # Build final lists, filtering out images whose files don't exist
        self.image_info = []
        self.annotations = []
        for img_id in valid_ids:
            info = image_info_map[img_id]
            img_path = os.path.join(images_dir, info["file_name"])
            if os.path.exists(img_path):
                self.image_info.append(info)
                self.annotations.append(annotations_by_image.get(img_id, []))

        # Auto-detect number of channels from first image
        if num_channels is not None:
            self.num_channels = num_channels
        elif len(self.image_info) > 0:
            first_path = os.path.join(images_dir, self.image_info[0]["file_name"])
            if first_path.lower().endswith((".tif", ".tiff")):
                with rasterio.open(first_path) as src:
                    self.num_channels = src.count
            else:
                img = Image.open(first_path)
                self.num_channels = len(img.getbands())
        else:
            self.num_channels = 3

    def __len__(self) -> int:
        """Return the number of images in the dataset."""
        return len(self.image_info)

    def _polygon_to_mask(
        self, segmentation: List[List[float]], height: int, width: int
    ) -> np.ndarray:
        """Convert COCO polygon segmentation to binary mask.

        Args:
            segmentation (list): List of polygon coordinate lists.
            height (int): Image height.
            width (int): Image width.

        Returns:
            np.ndarray: Binary mask of shape (height, width).
        """
        from skimage.draw import polygon as draw_polygon

        mask = np.zeros((height, width), dtype=np.uint8)
        for poly_coords in segmentation:
            # COCO format: [x1, y1, x2, y2, ..., xn, yn]
            coords = np.array(poly_coords).reshape(-1, 2)
            rr, cc = draw_polygon(coords[:, 1], coords[:, 0], shape=(height, width))
            mask[rr, cc] = 1
        return mask

    def _rle_to_mask(self, rle: Dict, height: int, width: int) -> np.ndarray:
        """Convert COCO RLE segmentation to binary mask.

        Args:
            rle (dict): RLE encoded mask with 'counts' and 'size' keys.
            height (int): Image height.
            width (int): Image width.

        Returns:
            np.ndarray: Binary mask of shape (height, width).
        """
        try:
            from pycocotools import mask as mask_utils

            if isinstance(rle["counts"], list):
                # Uncompressed RLE
                rle_obj = mask_utils.frPyObjects(rle, height, width)
                return mask_utils.decode(rle_obj).astype(np.uint8)
            else:
                return mask_utils.decode(rle).astype(np.uint8)
        except ImportError:
            # Fallback: manual RLE decode
            counts = rle["counts"]
            if isinstance(counts, str):
                # Compressed RLE - need pycocotools for this
                raise ImportError(
                    "pycocotools is required for compressed RLE masks. "
                    "Install with: pip install pycocotools"
                )
            # Uncompressed RLE: alternating 0-runs and 1-runs
            mask = np.zeros(height * width, dtype=np.uint8)
            pos = 0
            for i, count in enumerate(counts):
                if i % 2 == 1:  # Odd indices are foreground runs
                    mask[pos : pos + count] = 1
                pos += count
            return mask.reshape((height, width), order="F")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Get a single image and its annotations.

        Args:
            idx (int): Index of the image to retrieve.

        Returns:
            Tuple of (image_tensor, target_dict) where target_dict contains
            boxes, labels, masks, image_id, area, and iscrowd fields.
        """
        info = self.image_info[idx]
        img_path = os.path.join(self.images_dir, info["file_name"])
        height = info["height"]
        width = info["width"]

        # Load image
        if img_path.lower().endswith((".tif", ".tiff")):
            with rasterio.open(img_path) as src:
                image = src.read().astype(np.float32)
        else:
            img = Image.open(img_path).convert("RGB")
            image = np.array(img, dtype=np.float32).transpose(2, 0, 1)

        # Normalize to [0, 1]
        if image.max() > 1.0:
            image = image / 255.0

        # Handle channel count
        if image.shape[0] > self.num_channels:
            image = image[: self.num_channels]
        elif image.shape[0] < self.num_channels:
            padded = np.zeros(
                (self.num_channels, image.shape[1], image.shape[2]),
                dtype=np.float32,
            )
            padded[: image.shape[0]] = image
            image = padded

        image = torch.as_tensor(image, dtype=torch.float32)

        # Process annotations
        anns = self.annotations[idx]
        boxes = []
        masks = []
        labels = []

        for ann in anns:
            if self.compute_masks:
                # Decode segmentation mask
                seg = ann.get("segmentation")
                if seg is None:
                    continue

                if isinstance(seg, dict):
                    mask = self._rle_to_mask(seg, height, width)
                elif isinstance(seg, list) and len(seg) > 0:
                    mask = self._polygon_to_mask(seg, height, width)
                else:
                    continue

                # Filter by area
                area_val = mask.sum()
                if area_val < self.min_area:
                    continue

                # Get bounding box from annotation or compute from mask
                if "bbox" in ann:
                    x, y, w, h = ann["bbox"]
                    xmin, ymin = float(x), float(y)
                    xmax, ymax = float(x + w), float(y + h)
                else:
                    pos = np.where(mask)
                    if len(pos[0]) == 0:
                        continue
                    ymin, ymax = int(np.min(pos[0])), int(np.max(pos[0]))
                    xmin, xmax = int(np.min(pos[1])), int(np.max(pos[1]))

                if xmax <= xmin or ymax <= ymin:
                    continue

                boxes.append([xmin, ymin, xmax, ymax])
                masks.append(mask)
                labels.append(self.category_mapping.get(ann["category_id"], 1))
            else:
                # Bbox-only mode: skip expensive mask decoding
                if "bbox" not in ann:
                    continue
                x, y, w, h = ann["bbox"]
                if w < 1 or h < 1:
                    continue
                area_val = ann.get("area", w * h)
                if area_val < self.min_area:
                    continue
                xmin, ymin = float(x), float(y)
                xmax, ymax = float(x + w), float(y + h)
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(self.category_mapping.get(ann["category_id"], 1))

        # Use the actual COCO image id (not the dataset index)
        coco_image_id = info["id"]

        # Handle case with no valid instances
        if len(boxes) == 0:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "image_id": torch.tensor([coco_image_id]),
                "area": torch.zeros((0,), dtype=torch.float32),
                "iscrowd": torch.zeros((0,), dtype=torch.int64),
            }
            if self.compute_masks:
                target["masks"] = torch.zeros((0, height, width), dtype=torch.uint8)
        else:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            area = (boxes_t[:, 3] - boxes_t[:, 1]) * (boxes_t[:, 2] - boxes_t[:, 0])
            target = {
                "boxes": boxes_t,
                "labels": labels_t,
                "image_id": torch.tensor([coco_image_id]),
                "area": area,
                "iscrowd": torch.zeros_like(labels_t),
            }
            if self.compute_masks:
                target["masks"] = torch.as_tensor(np.array(masks), dtype=torch.uint8)

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


class Compose:
    """Custom compose transform that works with image and target."""

    def __init__(self, transforms: List[Callable]) -> None:
        """
        Initialize compose transform.

        Args:
            transforms (list): List of transforms to apply.
        """
        self.transforms = transforms

    def __call__(
        self, image: torch.Tensor, target: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    """Convert numpy.ndarray to tensor."""

    def __call__(
        self, image: torch.Tensor, target: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Apply transform to image and target.

        Args:
            image (torch.Tensor): Input image.
            target (dict): Target annotations.

        Returns:
            tuple: Transformed image and target.
        """
        return image, target


class RandomHorizontalFlip:
    """Random horizontal flip transform."""

    def __init__(self, prob: float = 0.5) -> None:
        """
        Initialize random horizontal flip.

        Args:
            prob (float): Probability of applying the flip.
        """
        self.prob = prob

    def __call__(
        self, image: torch.Tensor, target: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if random.random() < self.prob:
            # Flip image
            image = torch.flip(image, dims=[2])  # Flip along width dimension

            # Flip masks
            if "masks" in target and len(target["masks"]) > 0:
                target["masks"] = torch.flip(target["masks"], dims=[2])

            # Update boxes
            if "boxes" in target and len(target["boxes"]) > 0:
                boxes = target["boxes"]
                width = image.shape[2]
                boxes[:, 0], boxes[:, 2] = width - boxes[:, 2], width - boxes[:, 0]
                target["boxes"] = boxes

        return image, target


class RandomVerticalFlip:
    """Random vertical flip transform for detection data."""

    def __init__(self, prob: float = 0.5) -> None:
        """Initialize random vertical flip.

        Args:
            prob (float): Probability of applying the flip.
        """
        self.prob = prob

    def __call__(
        self, image: torch.Tensor, target: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if random.random() < self.prob:
            image = torch.flip(image, dims=[1])  # Flip along height dimension

            if "masks" in target and len(target["masks"]) > 0:
                target["masks"] = torch.flip(target["masks"], dims=[1])

            if "boxes" in target and len(target["boxes"]) > 0:
                boxes = target["boxes"]
                height = image.shape[1]
                boxes[:, 1], boxes[:, 3] = height - boxes[:, 3], height - boxes[:, 1]
                target["boxes"] = boxes

        return image, target


def get_transform(train: bool) -> torchvision.transforms.Compose:
    """
    Get transforms for data augmentation.

    Args:
        train (bool): Whether to include training-specific transforms.

    Returns:
        Compose: Composed transforms.
    """
    transforms = []
    transforms.append(ToTensor())

    if train:
        transforms.append(RandomHorizontalFlip(0.5))
        transforms.append(RandomVerticalFlip(0.5))

    return Compose(transforms)


def collate_fn(
    batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[Tuple[torch.Tensor, ...], Tuple[Dict[str, torch.Tensor], ...]]:
    """
    Custom collate function for batching samples.

    Args:
        batch (list): List of (image, target) tuples.

    Returns:
        tuple: Tuple of images and targets.
    """
    return tuple(zip(*batch))


def _make_amp_context(device: torch.device, use_amp: bool):
    """Return a safe torch.amp.autocast context for CUDA, MPS, or CPU bfloat16."""
    import contextlib

    if not use_amp:
        return contextlib.nullcontext()

    dev_type = torch.device(device).type
    if dev_type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if dev_type == "cpu":
        return torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
    if dev_type == "mps":
        try:
            return torch.amp.autocast(device_type="mps", dtype=torch.float16)
        except (RuntimeError, ValueError, TypeError):
            return contextlib.nullcontext()
    return contextlib.nullcontext()


def _make_grad_scaler(device: torch.device, use_amp: bool):
    """Create a GradScaler for CUDA FP16 AMP, or None on CPU/MPS or when disabled."""
    if not use_amp or torch.device(device).type != "cuda":
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def _validate_grad_accum_steps(grad_accum_steps: int) -> int:
    """Validate that grad_accum_steps is a positive integer."""
    if (
        isinstance(grad_accum_steps, bool)
        or not isinstance(grad_accum_steps, int)
        or grad_accum_steps < 1
    ):
        raise ValueError(
            f"grad_accum_steps must be a positive integer, got {grad_accum_steps!r}."
        )
    return grad_accum_steps


def _detection_optimizer_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[Any],
    grad_accum_steps: int,
    accum_count: int,
    max_norm: float = 1.0,
) -> None:
    """Unscale, normalize partial accumulation windows, clip, and step optimizer."""
    grad_scale = (
        float(grad_accum_steps) / float(accum_count)
        if accum_count < grad_accum_steps
        else 1.0
    )
    if scaler is not None:
        scaler.unscale_(optimizer)
    if grad_scale != 1.0:
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(grad_scale)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _atomic_torch_save(payload: Any, path: str) -> None:
    """Atomically save a PyTorch checkpoint via a unique temp file and os.replace."""
    import tempfile

    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=parent or ".",
        prefix=f".{os.path.basename(abs_path)}.",
        suffix=".tmp",
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, abs_path)
        tmp_path = ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    device: torch.device,
    epoch: int,
    print_freq: int = 10,
    verbose: bool = True,
    use_amp: bool = False,
    grad_accum_steps: int = 1,
    scaler: Optional[Any] = None,
) -> float:
    """
    Train the model for one epoch.

    Args:
        model (torch.nn.Module): The model to train.
        optimizer (torch.optim.Optimizer): The optimizer to use.
        data_loader (torch.utils.data.DataLoader): DataLoader for training data.
        device (torch.device): Device to train on.
        epoch (int): Current epoch number.
        print_freq (int): How often to print progress.
        verbose (bool): Whether to print detailed progress.
        use_amp (bool): Enable automatic mixed precision autocast. Defaults to False.
        grad_accum_steps (int): Number of micro-batches to accumulate before
            stepping the optimizer. Defaults to 1.
        scaler (GradScaler, optional): Optional GradScaler for CUDA FP16 AMP.

    Returns:
        float: Average loss for the epoch.
    """
    grad_accum_steps = _validate_grad_accum_steps(grad_accum_steps)
    model.train()
    total_loss = 0.0
    num_batches = 0
    try:
        total_steps: Optional[int] = len(data_loader)
    except TypeError:
        total_steps = None

    start_time = time.time()
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    skipped_batches = 0

    for i, (images, targets) in enumerate(data_loader):
        # Move images and targets to device
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Forward pass
        with _make_amp_context(device, use_amp):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        # Skip batches with NaN/Inf loss to prevent gradient corruption
        if not torch.isfinite(losses):
            skipped_batches += 1
            if grad_accum_steps == 1:
                optimizer.zero_grad(set_to_none=True)
            continue

        # Backward pass with gradient accumulation scaling
        scaled_loss = losses / grad_accum_steps
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        accum_count += 1
        if accum_count >= grad_accum_steps:
            _detection_optimizer_step(
                model, optimizer, scaler, grad_accum_steps, accum_count
            )
            accum_count = 0

        # Track loss
        total_loss += losses.item()
        num_batches += 1

        # Print progress
        if i % print_freq == 0:
            elapsed_time = time.time() - start_time
            if verbose:
                batch_label = (
                    f"{i + 1}/{total_steps}" if total_steps is not None else f"{i + 1}"
                )
                logger.info(
                    f"Epoch: {epoch + 1}, Batch: {batch_label}, Loss: {losses.item():.4f}, Time: {elapsed_time:.2f}s"
                )
            start_time = time.time()

    # Flush any remaining accumulated gradients if the last batch was skipped
    # or if data_loader does not implement __len__ (e.g., IterableDataset)
    if accum_count > 0:
        _detection_optimizer_step(
            model, optimizer, scaler, grad_accum_steps, accum_count
        )

    if skipped_batches > 0:
        if total_steps is not None:
            logger.warning(
                "Epoch %d skipped %d/%d batches due to non-finite loss.",
                epoch + 1,
                skipped_batches,
                total_steps,
            )
        else:
            logger.warning(
                "Epoch %d skipped %d batches due to non-finite loss.",
                epoch + 1,
                skipped_batches,
            )

    # Calculate average loss (only over non-skipped batches)
    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


def evaluate(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    use_mask_iou: bool = True,
) -> Dict[str, float]:
    """
    Evaluate the model on the validation set.

    Args:
        model (torch.nn.Module): The model to evaluate.
        data_loader (torch.utils.data.DataLoader): DataLoader for validation data.
        device (torch.device): Device to evaluate on.
        use_mask_iou (bool): If True, compute IoU from instance masks
            (requires Mask R-CNN). If False, compute IoU from bounding
            boxes. Defaults to True.

    Returns:
        dict: Evaluation metrics including loss and IoU.
    """
    model.eval()

    # Initialize metrics
    total_loss = 0
    num_loss_batches = 0
    iou_scores = []

    with torch.no_grad():
        for images, targets in data_loader:
            # Move to device
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Mask R-CNN only returns losses in train mode.  We
            # temporarily enable training-mode forward while keeping
            # BatchNorm and Dropout frozen so running stats and
            # stochastic layers are not affected by validation data.
            if len(targets) > 0:
                try:
                    model.train()
                    # Freeze BN/Dropout after switching to train mode so running
                    # stats and stochastic layers are not affected by validation data.
                    for mod in model.modules():
                        if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.Dropout)):
                            mod.eval()
                    loss_dict = model(images, targets)
                    model.eval()
                    if isinstance(loss_dict, dict):
                        losses = sum(loss for loss in loss_dict.values())
                        if torch.isfinite(losses):
                            total_loss += losses.item()
                            num_loss_batches += 1
                except (RuntimeError, ValueError) as e:
                    import warnings

                    warnings.warn(
                        f"Could not compute val loss for a batch: {e}",
                        stacklevel=2,
                    )
                    model.eval()

            # Get predictions (model must be in eval mode)
            outputs = model(images)

            # Calculate IoU for each image
            for i, output in enumerate(outputs):
                if use_mask_iou:
                    # Mask-based IoU (Mask R-CNN)
                    has_pred = "masks" in output and len(output["masks"]) > 0
                    has_target = "masks" in targets[i] and len(targets[i]["masks"]) > 0
                    if not has_pred and not has_target:
                        continue
                    if not has_pred or not has_target:
                        iou_scores.append(0.0)
                        continue

                    pred_masks = (output["masks"].squeeze(1) > 0.5).float()
                    pred_combined = (
                        torch.max(pred_masks, dim=0)[0]
                        if pred_masks.shape[0] > 0
                        else torch.zeros_like(targets[i]["masks"][0])
                    )
                    target_combined = (
                        torch.max(targets[i]["masks"], dim=0)[0]
                        if targets[i]["masks"].shape[0] > 0
                        else torch.zeros_like(pred_combined)
                    )

                    intersection = (pred_combined * target_combined).sum().item()
                    union = ((pred_combined + target_combined) > 0).sum().item()
                    if union > 0:
                        iou_scores.append(intersection / union)
                else:
                    # Box-based IoU (Faster R-CNN, RetinaNet, FCOS)
                    pred_boxes = output["boxes"]
                    target_boxes = targets[i]["boxes"]
                    if len(pred_boxes) == 0 and len(target_boxes) == 0:
                        continue
                    if len(pred_boxes) == 0 or len(target_boxes) == 0:
                        iou_scores.append(0.0)
                        continue

                    iou_matrix = torchvision.ops.box_iou(pred_boxes, target_boxes)
                    # Best IoU for each ground truth box
                    best_ious = iou_matrix.max(dim=0)[0]
                    iou_scores.append(best_ious.mean().item())

    # Calculate metrics
    avg_loss = total_loss / num_loss_batches if num_loss_batches > 0 else float("inf")
    avg_iou = sum(iou_scores) / len(iou_scores) if iou_scores else 0

    return {"loss": avg_loss, "IoU": avg_iou}


def visualize_predictions(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    num_samples: int = 5,
    output_dir: Optional[str] = None,
) -> None:
    """
    Visualize model predictions.

    Args:
        model (torch.nn.Module): Trained model.
        dataset (torch.utils.data.Dataset): Dataset to visualize.
        device (torch.device): Device to run inference on.
        num_samples (int): Number of samples to visualize.
        output_dir (str, optional): Directory to save visualizations. If None,
            visualizations are displayed but not saved.
    """
    model.eval()

    # Create output directory if needed
    if output_dir:
        os.makedirs(os.path.abspath(output_dir), exist_ok=True)

    # Select random samples
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))

    for idx in indices:
        # Get image and target
        image, target = dataset[idx]

        # Convert to device and add batch dimension
        image = image.to(device)
        image_batch = [image]

        # Get prediction
        with torch.no_grad():
            output = model(image_batch)[0]

        # Convert image from CHW to HWC for display (first 3 bands as RGB)
        rgb_image = image[:3].cpu().numpy()
        rgb_image = np.transpose(rgb_image, (1, 2, 0))
        rgb_image = np.clip(rgb_image, 0, 1)  # Ensure values are in [0,1]

        # Create binary ground truth mask (combine all instances)
        gt_masks = target["masks"].cpu().numpy()
        gt_combined = (
            np.max(gt_masks, axis=0)
            if len(gt_masks) > 0
            else np.zeros((image.shape[1], image.shape[2]), dtype=np.uint8)
        )

        # Create binary prediction mask (combine all instances with score > 0.5)
        pred_masks = output["masks"].cpu().numpy()
        pred_scores = output["scores"].cpu().numpy()
        high_conf_indices = pred_scores > 0.5

        pred_combined = np.zeros((image.shape[1], image.shape[2]), dtype=np.float32)
        if np.any(high_conf_indices):
            for mask in pred_masks[high_conf_indices]:
                # Apply threshold to each predicted mask
                binary_mask = (mask[0] > 0.5).astype(np.float32)
                # Combine with existing masks
                pred_combined = np.maximum(pred_combined, binary_mask)

        # Create figure
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))

        # Show RGB image
        axs[0].imshow(rgb_image)
        axs[0].set_title("RGB Image")
        axs[0].axis("off")

        # Show prediction
        axs[1].imshow(pred_combined, cmap="viridis")
        axs[1].set_title(f"Predicted Buildings: {np.sum(high_conf_indices)} instances")
        axs[1].axis("off")

        # Show ground truth
        axs[2].imshow(gt_combined, cmap="viridis")
        axs[2].set_title(f"Ground Truth: {len(gt_masks)} instances")
        axs[2].axis("off")

        plt.tight_layout()

        # Save or show
        if output_dir:
            plt.savefig(os.path.join(output_dir, f"prediction_{idx}.png"))
            plt.close()
        else:
            plt.show()


def _load_detection_state_dict(model: torch.nn.Module, state_dict: dict) -> None:
    """Load weights saved from the base model or the DataParallel wrapper.

    Best and resumable checkpoints store the underlying module's keys, while
    files such as ``final_model.pth`` store the wrapper's ``module.``-prefixed
    keys when the model was wrapped. Either form loads into either a wrapped
    or an unwrapped model.

    Args:
        model: The model to load into, optionally wrapped in DataParallel.
        state_dict: Weights saved from a wrapped or an unwrapped model.
    """
    prefixed = bool(state_dict) and all(key.startswith("module.") for key in state_dict)
    if isinstance(model, torch.nn.DataParallel):
        # The key comparison covers a module whose own keys start with
        # "module.", which must not be treated as wrapper keys.
        if not prefixed or state_dict.keys() == model.module.state_dict().keys():
            model = model.module
    elif prefixed and state_dict.keys() != model.state_dict().keys():
        state_dict = {key[len("module.") :]: value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)


def train_MaskRCNN_model(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    input_format: str = "directory",
    num_channels: int = 3,
    num_classes: int = 2,
    model: Optional[torch.nn.Module] = None,
    pretrained: bool = True,
    pretrained_model_path: Optional[str] = None,
    batch_size: int = 4,
    num_epochs: int = 10,
    learning_rate: float = 0.005,
    seed: int = 42,
    val_split: float = 0.2,
    visualize: bool = False,
    resume_training: bool = False,
    print_freq: int = 10,
    device: Optional[torch.device] = None,
    num_workers: Optional[int] = None,
    verbose: bool = True,
    model_name: str = "maskrcnn_resnet50_fpn",
    instance_labels: bool = False,
    multiclass: bool = False,
    early_stopping_patience: Optional[int] = None,
    early_stopping_min_delta: float = 0.0,
    use_amp: bool = False,
    grad_accum_steps: int = 1,
    resume_from: Optional[str] = None,
) -> torch.nn.Module:
    """Train and evaluate Mask R-CNN model for instance segmentation.

    This function trains a Mask R-CNN model for instance segmentation using the
    provided dataset. It supports loading a pretrained model to either initialize
    the backbone or to continue training from a specific checkpoint.

    Args:
        images_dir (str): Directory containing image GeoTIFF files (for 'directory' format),
            or root directory containing images/ subdirectory (for 'yolo' format),
            or directory containing images (for 'coco' and 'coco_detection' formats).
        labels_dir (str): Directory containing label GeoTIFF files (for 'directory' format),
            or path to COCO annotations JSON file (for 'coco' and 'coco_detection' formats),
            or not used (for 'yolo' format - labels are in images_dir/labels/).
        output_dir (str): Directory to save model checkpoints and results.
        input_format (str): Input data format - 'directory' (default), 'coco',
            'coco_detection', or 'yolo'.
            - 'directory': Standard directory structure with separate images_dir and labels_dir
            - 'coco': COCO JSON format with pre-rendered label TIFFs
            - 'coco_detection': COCO JSON with direct annotation parsing for multi-class
              detection. Automatically sets num_classes from annotations if num_classes is
              2 (default). labels_dir should be the path to the COCO annotations JSON file.
            - 'yolo': YOLO format (images_dir is root with images/ and labels/ subdirectories)
        num_channels (int, optional): Number of input channels. If None, auto-detected.
            Defaults to 3.
        num_classes (int, optional): Number of output classes including background.
            For binary detection (e.g., building vs background), use 2.
            For multi-class detection, use N+1 where N is the number of object
            classes. For 'coco_detection' format, this is auto-detected from
            annotations if left at default (2). Defaults to 2.
        model (torch.nn.Module, optional): Predefined model. If None, a new model is created.
        pretrained (bool): Whether to use pretrained backbone. This is ignored if
            pretrained_model_path is provided. Defaults to True.
        pretrained_model_path (str, optional): Path to a .pth file to load as a
            pretrained model for continued training. Defaults to None.
        batch_size (int): Batch size for training. Defaults to 4.
        num_epochs (int): Number of training epochs. Defaults to 10.
        learning_rate (float): Initial learning rate. Defaults to 0.005.
        seed (int): Random seed for reproducibility. Defaults to 42.
        val_split (float): Fraction of data to use for validation (0-1). Defaults to 0.2.
        visualize (bool): Whether to generate visualizations of model predictions.
            Defaults to False.
        resume_training (bool): If True and pretrained_model_path is provided,
            will try to load optimizer and scheduler states as well. Defaults to False.
        print_freq (int): Frequency of printing training progress. Defaults to 10.
        device (torch.device): Device to train on. If None, uses CUDA if available.
        num_workers (int): Number of workers for data loading. If None, uses 0.
            GeoTIFF loading through rasterio/GDAL can hang when forked by
            DataLoader workers, especially in notebooks. Pass a positive value
            explicitly when multiprocessing is known to be stable.
        verbose (bool): If True, prints detailed training progress. Defaults to True.
        model_name (str): Name of the model architecture. Defaults to
            "maskrcnn_resnet50_fpn".
        instance_labels (bool): If True, treat label mask pixel values as
            pre-assigned instance IDs instead of running connected-component
            labeling. Use this when label masks already encode unique integers
            per object (e.g., Fields of The World dataset). Defaults to False.
        multiclass (bool): If True (and ``input_format='directory'``), read
            per-instance class IDs from the label mask pixel values by
            running connected-component labeling *per class value*. Use
            this with ``num_classes > 2`` for multi-class training where
            pixel values encode class IDs (1..N, with 0 reserved for
            background). When ``num_classes > 2`` and this is left False
            (directory input format, no ``instance_labels``), a warning is
            emitted because every target would silently collapse to class 1.
            Defaults to False. Cannot be combined with ``instance_labels=True``.
        early_stopping_patience (int, optional): Number of epochs to wait for
            improvement before stopping training. Defaults to None.
        early_stopping_min_delta (float): Minimum change in the monitored metric
            (IoU) to qualify as an improvement. Defaults to 0.0.
    Returns:
        None: Model weights are saved to output_dir.

    Raises:
        FileNotFoundError: If pretrained_model_path is provided but file doesn't exist.
        RuntimeError: If there's an issue loading the pretrained model.
    """

    import datetime

    # Set random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Create output directory
    os.makedirs(os.path.abspath(output_dir), exist_ok=True)

    # Get device
    if device is None:
        device = get_device()
    logger.info(f"Using device: {device}")

    # Validate input paths before proceeding
    _validate_training_paths(images_dir, labels_dir, output_dir, input_format)

    # Get all image and label files based on input format
    use_coco_detection = input_format.lower() == "coco_detection"

    if use_coco_detection:
        # COCO detection format: read annotations directly from COCO JSON
        if verbose:
            logger.info(f"Loading COCO detection annotations from {labels_dir}")

        # Create a full dataset to determine image IDs, then split
        _needs_masks = model_has_masks(model_name)
        full_dataset = COCODetectionDataset(
            coco_json_path=labels_dir,
            images_dir=images_dir,
            transforms=None,
            num_channels=num_channels,
            min_area=10,
            compute_masks=_needs_masks,
        )

        # Auto-detect num_classes from annotations when not explicitly set.
        # We check for the default (2) AND that the dataset has more classes,
        # so explicitly passing num_classes=2 for a binary COCO dataset still
        # works (the dataset won't have more than 2 classes in that case).
        detected = full_dataset.num_classes
        if num_classes == 2 and detected > 2:
            num_classes = detected
            if verbose:
                logger.info(
                    f"Auto-detected {num_classes} classes "
                    f"(including background): {full_dataset.class_names}"
                )

        # Split image indices into train and validation
        all_indices = list(range(len(full_dataset)))
        train_indices, val_indices = train_test_split(
            all_indices, test_size=val_split, random_state=seed
        )

        # Get image IDs for each split
        train_image_ids = [full_dataset.image_info[i]["id"] for i in train_indices]
        val_image_ids = [full_dataset.image_info[i]["id"] for i in val_indices]

        logger.info(
            f"Training on {len(train_indices)} images, "
            f"validating on {len(val_indices)} images"
        )

        # Create split datasets
        train_dataset = COCODetectionDataset(
            coco_json_path=labels_dir,
            images_dir=images_dir,
            image_ids=train_image_ids,
            category_mapping=full_dataset.category_mapping,
            transforms=get_transform(train=True),
            num_channels=num_channels,
            min_area=10,
            compute_masks=_needs_masks,
        )
        val_dataset = COCODetectionDataset(
            coco_json_path=labels_dir,
            images_dir=images_dir,
            image_ids=val_image_ids,
            category_mapping=full_dataset.category_mapping,
            transforms=get_transform(train=False),
            num_channels=num_channels,
            min_area=10,
            compute_masks=_needs_masks,
        )

    elif input_format.lower() == "coco":
        # Parse COCO format annotations
        if verbose:
            logger.info(f"Loading COCO format annotations from {labels_dir}")
        # For COCO format, labels_dir is path to instances.json
        # Labels are typically in a "labels" directory parallel to "annotations"
        coco_root = os.path.dirname(os.path.dirname(labels_dir))  # Go up two levels
        labels_directory = os.path.join(coco_root, "labels")
        image_files, label_files = parse_coco_annotations(
            labels_dir, images_dir, labels_directory
        )
    elif input_format.lower() == "yolo":
        # Parse YOLO format annotations
        if verbose:
            logger.info(f"Loading YOLO format data from {images_dir}")
        image_files, label_files = parse_yolo_annotations(images_dir)
    else:
        # Default: directory format
        # Support multiple image formats: GeoTIFF, PNG, JPG, JPEG, TIF, TIFF
        image_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
        label_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")

        image_files = sorted(
            [
                os.path.join(images_dir, f)
                for f in os.listdir(images_dir)
                if f.lower().endswith(image_extensions)
            ]
        )
        label_files = sorted(
            [
                os.path.join(labels_dir, f)
                for f in os.listdir(labels_dir)
                if f.lower().endswith(label_extensions)
            ]
        )

        # Ensure matching files
        if len(image_files) != len(label_files):
            logger.warning(
                "Warning: Number of image files and label files don't match!"
            )
            # Find matching files by basename
            basenames = [os.path.basename(f) for f in image_files]
            label_files = [
                os.path.join(labels_dir, os.path.basename(f))
                for f in image_files
                if os.path.exists(os.path.join(labels_dir, os.path.basename(f)))
            ]
            image_files = [
                f
                for f, b in zip(image_files, basenames)
                if os.path.exists(os.path.join(labels_dir, b))
            ]
            logger.info(f"Using {len(image_files)} matching files")

    if not use_coco_detection:
        logger.info(
            f"Found {len(image_files)} image files and {len(label_files)} label files"
        )

        # Warn when users request multi-class training but forget to opt in
        # to multiclass label parsing: every target would silently become
        # class 1 and the model could only learn the first foreground class.
        if (
            input_format.lower() == "directory"
            and num_classes > 2
            and not multiclass
            and not instance_labels
        ):
            logger.warning(
                "num_classes=%d was requested but multiclass=False; "
                "ObjectDetectionDataset will assign every instance label=1 "
                "and the model will only learn one foreground class. "
                "Pass multiclass=True to read class IDs from label mask "
                "pixel values.",
                num_classes,
            )

        # Split data into train and validation sets
        train_imgs, val_imgs, train_labels, val_labels = train_test_split(
            image_files, label_files, test_size=val_split, random_state=seed
        )

        logger.info(
            f"Training on {len(train_imgs)} images, "
            f"validating on {len(val_imgs)} images"
        )

        # Create datasets
        train_dataset = ObjectDetectionDataset(
            train_imgs,
            train_labels,
            transforms=get_transform(train=True),
            num_channels=num_channels,
            instance_labels=instance_labels,
            multiclass=multiclass,
        )
        val_dataset = ObjectDetectionDataset(
            val_imgs,
            val_labels,
            transforms=get_transform(train=False),
            num_channels=num_channels,
            instance_labels=instance_labels,
            multiclass=multiclass,
        )

    # Use a conservative default to avoid rasterio/GDAL multiprocessing hangs.
    # Pass a positive num_workers explicitly for faster loading when stable.
    if num_workers is None:
        num_workers = 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )

    # Initialize model
    if model is None:
        model = get_detection_model(
            model_name=model_name,
            num_classes=num_classes,
            num_channels=num_channels,
            pretrained=pretrained,
        )
    model.to(device)

    # Set up optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params, lr=learning_rate, momentum=0.9, weight_decay=0.0005
    )

    # Validate gradient accumulation and resume arguments
    grad_accum_steps = _validate_grad_accum_steps(grad_accum_steps)
    if resume_from is not None:
        if pretrained_model_path is not None and os.path.abspath(
            pretrained_model_path
        ) != os.path.abspath(resume_from):
            raise ValueError(
                "Pass either resume_from or pretrained_model_path, not two different paths."
            )
        pretrained_model_path = resume_from
        resume_training = True

    # Set up AMP GradScaler (active on CUDA when use_amp=True)
    scaler = _make_grad_scaler(device, use_amp)

    # Set up learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)

    # Initialize training variables
    start_epoch = 0
    best_iou = 0
    epochs_without_improvement = 0

    # Initialize training history
    training_history = {
        "train_loss": [],
        "val_loss": [],
        "val_iou": [],
        "epochs": [],
        "lr": [],
    }

    # Load pretrained model if provided
    if pretrained_model_path:
        if not os.path.exists(pretrained_model_path):
            raise FileNotFoundError(
                f"Pretrained model file not found: {pretrained_model_path}"
            )

        logger.info(f"Loading pretrained model from: {pretrained_model_path}")
        try:
            # Check if it's a full checkpoint or just model weights
            checkpoint = _safe_torch_load(pretrained_model_path, map_location=device)

            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                # It's a checkpoint with extra information
                _load_detection_state_dict(model, checkpoint["model_state_dict"])

                if resume_training:
                    # Resume from checkpoint
                    start_epoch = checkpoint.get("epoch", 0) + 1
                    best_iou = checkpoint.get("best_iou", 0)
                    epochs_without_improvement = checkpoint.get(
                        "epochs_without_improvement", 0
                    )

                    if "optimizer_state_dict" in checkpoint:
                        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

                    if "scheduler_state_dict" in checkpoint:
                        lr_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

                    if (
                        scaler is not None
                        and checkpoint.get("scaler_state_dict") is not None
                    ):
                        scaler.load_state_dict(checkpoint["scaler_state_dict"])

                    logger.info(f"Resuming training from epoch {start_epoch}")
                    logger.info(f"Previous best IoU: {best_iou:.4f}")
            else:
                # Assume it's just the model weights
                _load_detection_state_dict(model, checkpoint)

            logger.info("Pretrained model loaded successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to load pretrained model: {str(e)}")

    # Training loop
    for epoch in range(start_epoch, num_epochs):
        # Train one epoch
        train_loss = train_one_epoch(
            model,
            optimizer,
            train_loader,
            device,
            epoch,
            print_freq,
            verbose,
            use_amp=use_amp,
            grad_accum_steps=grad_accum_steps,
            scaler=scaler,
        )

        # Update learning rate
        lr_scheduler.step()

        # Evaluate
        eval_metrics = evaluate(
            model, val_loader, device, use_mask_iou=model_has_masks(model_name)
        )
        current_iou = eval_metrics["IoU"]  # Save IoU to check improvement

        # Record training history
        training_history["train_loss"].append(train_loss)
        training_history["val_loss"].append(eval_metrics["loss"])
        training_history["val_iou"].append(eval_metrics["IoU"])
        training_history["epochs"].append(epoch + 1)
        training_history["lr"].append(optimizer.param_groups[0]["lr"])

        # Print metrics
        logger.info(
            f"Epoch {epoch+1}/{num_epochs}: Train Loss: {train_loss:.4f}, Val Loss: {eval_metrics['loss']:.4f}, Val IoU: {eval_metrics['IoU']:.4f}"
        )

        # Checking IoU improvement for earlystop and prevent overfitting
        model_to_save = (
            model.module if isinstance(model, torch.nn.DataParallel) else model
        )
        should_stop = False
        if current_iou > best_iou + early_stopping_min_delta:
            best_iou = current_iou
            epochs_without_improvement = 0
            logger.info("Saving best model with IoU: %.4f", best_iou)
            torch.save(
                model_to_save.state_dict(), os.path.join(output_dir, "best_model.pth")
            )
            torch.save(
                training_history, os.path.join(output_dir, "training_history.pth")
            )
        else:
            epochs_without_improvement += 1
            if (
                early_stopping_patience is not None
                and epochs_without_improvement >= early_stopping_patience
            ):
                should_stop = True

        # Save resumable checkpoint atomically after updating best_iou (and before any break)
        _atomic_torch_save(
            {
                "epoch": epoch,
                "model_state_dict": model_to_save.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": lr_scheduler.state_dict(),
                "scaler_state_dict": (
                    scaler.state_dict() if scaler is not None else None
                ),
                "best_iou": best_iou,
                "epochs_without_improvement": epochs_without_improvement,
            },
            os.path.join(output_dir, "last_checkpoint.pth"),
        )

        if should_stop:
            break

    # Save final model
    torch.save(model.state_dict(), os.path.join(output_dir, "final_model.pth"))

    # Save training history
    torch.save(training_history, os.path.join(output_dir, "training_history.pth"))

    # Load best model for evaluation and visualization if saved
    best_model_path = os.path.join(output_dir, "best_model.pth")
    if os.path.exists(best_model_path):
        _load_detection_state_dict(
            model, _safe_torch_load(best_model_path, map_location=device)
        )
    else:
        logger.warning(
            "best_model.pth not found in %s; evaluating with final epoch weights.",
            output_dir,
        )

    # Final evaluation
    final_metrics = evaluate(
        model, val_loader, device, use_mask_iou=model_has_masks(model_name)
    )
    logger.info(
        f"Final Evaluation - Loss: {final_metrics['loss']:.4f}, IoU: {final_metrics['IoU']:.4f}"
    )

    # Visualize results
    if visualize:
        logger.info("Generating visualizations...")
        visualize_predictions(
            model,
            val_dataset,
            device,
            num_samples=5,
            output_dir=os.path.join(output_dir, "visualizations"),
        )

    # Save training summary
    with open(os.path.join(output_dir, "training_summary.txt"), "w") as f:
        f.write(
            f"Training completed on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        f.write(f"Total epochs: {num_epochs}\n")
        f.write(f"Best validation IoU: {best_iou:.4f}\n")
        f.write(f"Final validation IoU: {final_metrics['IoU']:.4f}\n")
        f.write(f"Final validation loss: {final_metrics['loss']:.4f}\n")

        if pretrained_model_path:
            f.write(f"Started from pretrained model: {pretrained_model_path}\n")
            if resume_training:
                f.write(f"Resumed training from epoch {start_epoch}\n")

    logger.info(f"Training complete! Trained model saved to {output_dir}")


def _pad_window(
    window: np.ndarray,
    window_size: int,
) -> tuple:
    """Pad an undersized edge tile to ``(C, window_size, window_size)``.

    Args:
        window: Array of shape ``(C, H, W)`` read from a raster window.
        window_size: Target spatial size for the model input.

    Returns:
        A tuple ``(padded_window, actual_h, actual_w)`` where
        ``padded_window`` has shape ``(C, window_size, window_size)`` and
        ``actual_h``/``actual_w`` are the original spatial dimensions.
    """
    actual_h = window.shape[1]
    actual_w = window.shape[2]
    if actual_h < window_size or actual_w < window_size:
        padded = np.zeros(
            (window.shape[0], window_size, window_size),
            dtype=window.dtype,
        )
        padded[:, :actual_h, :actual_w] = window
        return padded, actual_h, actual_w
    return window, actual_h, actual_w


def _sliding_window_starts(length: int, window_size: int, overlap: int) -> List[int]:
    """Return start offsets of sliding windows that cover ``[0, length)``.

    Windows advance by ``window_size - overlap``. The last window is aligned with the
    far edge so the whole extent is covered, and no window is repeated. When
    ``length`` is not larger than ``window_size``, a single window starting at 0 is
    returned and the caller pads it (see :func:`_pad_window`).

    Args:
        length: Size of the image along one axis, in pixels.
        window_size: Size of the sliding window, in pixels.
        overlap: Overlap between adjacent windows, in pixels.

    Returns:
        Sorted list of window start offsets.

    Raises:
        ValueError: If ``overlap`` is negative or not smaller than ``window_size``.
            A negative overlap would step past the window and leave pixels uncovered.
    """
    if not 0 <= overlap < window_size:
        raise ValueError(
            "overlap must satisfy 0 <= overlap < window_size, "
            f"got overlap={overlap} and window_size={window_size}"
        )
    stride = window_size - overlap
    if length <= window_size:
        return [0]
    starts = list(range(0, length - window_size, stride))
    starts.append(length - window_size)
    return starts


def inference_on_geotiff(
    model: torch.nn.Module,
    geotiff_path: str,
    output_path: str,
    window_size: int = 512,
    overlap: int = 256,
    confidence_threshold: float = 0.5,
    batch_size: int = 4,
    num_channels: int = 3,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Tuple[str, float]:
    """
    Perform inference on a large GeoTIFF using a sliding window approach with improved blending.

    The nodata value of the input is kept in the output unless a pixel is
    predicted as that value, which would hide it (for example class 0 when
    the input nodata is 0). In that case the output has no nodata value.

    Args:
        model (torch.nn.Module): Trained model for inference.
        geotiff_path (str): Path to input GeoTIFF file.
        output_path (str): Path to save output mask GeoTIFF.
        window_size (int): Size of sliding window for inference.
        overlap (int): Overlap between adjacent windows.
        confidence_threshold (float): Confidence threshold for predictions (0-1).
        batch_size (int): Batch size for inference.
        num_channels (int): Number of channels to use from the input image.
        device (torch.device, optional): Device to run inference on. If None, uses CUDA if available.
        **kwargs: Additional arguments.

    Returns:
        tuple: Tuple containing output path and inference time in seconds.
    """
    if device is None:
        device = get_device()

    # Put model in evaluation mode
    model.to(device)
    model.eval()

    # Open the GeoTIFF
    with rasterio.open(geotiff_path) as src:
        # Read metadata
        meta = src.meta
        meta["driver"] = "GTiff"
        height = src.height
        width = src.width

        # Update metadata for output raster
        out_meta = meta.copy()
        out_meta.update(
            {"count": 1, "dtype": "uint8"}  # Single band for mask  # Binary mask
        )
        _clear_incompatible_nodata(out_meta, "uint8")

        # We'll use two arrays:
        # 1. For accumulating predictions
        pred_accumulator = np.zeros((height, width), dtype=np.float32)
        # 2. For tracking how many predictions contribute to each pixel
        count_accumulator = np.zeros((height, width), dtype=np.float32)

        # Window origins that cover every pixel without repeating a window; an image
        # smaller than the window gets one padded window at the origin.
        y_starts = _sliding_window_starts(height, window_size, overlap)
        x_starts = _sliding_window_starts(width, window_size, overlap)

        total_windows = len(y_starts) * len(x_starts)
        logger.info(
            f"Processing {total_windows} windows with size {window_size}x{window_size} and overlap {overlap}..."
        )

        # Create progress bar
        pbar = tqdm(total=total_windows)

        # Process in batches
        batch_inputs = []
        batch_positions = []
        batch_count = 0

        start_time = time.time()

        # Slide window over the image - make sure we cover the entire image
        last_i, last_j = len(y_starts) - 1, len(x_starts) - 1
        for i, y in enumerate(y_starts):
            for j, x in enumerate(x_starts):

                # Read window
                window = src.read(window=Window(x, y, window_size, window_size))

                # Check if window is valid
                if window.shape[1] != window_size or window.shape[2] != window_size:
                    # This can happen at image edges - adjust window size
                    current_height = window.shape[1]
                    current_width = window.shape[2]
                    if current_height == 0 or current_width == 0:
                        continue  # Skip empty windows
                else:
                    current_height = window_size
                    current_width = window_size

                window, current_height, current_width = _pad_window(window, window_size)

                # Normalize and prepare input
                image = _normalize_image_array(window, num_channels, None)

                # Convert to tensor
                image_tensor = torch.tensor(image, device=device)

                # Add to batch
                batch_inputs.append(image_tensor)
                batch_positions.append((y, x, current_height, current_width))
                batch_count += 1

                # Process batch when it reaches the batch size or at the end
                if batch_count == batch_size or (i == last_i and j == last_j):
                    # Forward pass
                    with torch.no_grad():
                        outputs = model(batch_inputs)

                    # Process each output in the batch
                    for idx, output in enumerate(outputs):
                        y_pos, x_pos, h, w = batch_positions[idx]

                        # Create weight matrix that gives higher weight to center pixels
                        # while preserving full weight on outer raster boundaries.
                        if overlap <= 1:
                            weight = np.ones((h, w), dtype=np.float32)
                        else:
                            half_overlap = overlap / 2.0
                            y_grid, x_grid = np.mgrid[0:h, 0:w]
                            full = np.full((h, w), half_overlap, dtype=np.float32)

                            # Only taper sides that border another window
                            dist_from_left = (
                                x_grid.astype(np.float32) if x_pos > 0 else full
                            )
                            dist_from_right = (
                                (w - x_grid - 1).astype(np.float32)
                                if (x_pos + w) < width
                                else full
                            )
                            dist_from_top = (
                                y_grid.astype(np.float32) if y_pos > 0 else full
                            )
                            dist_from_bottom = (
                                (h - y_grid - 1).astype(np.float32)
                                if (y_pos + h) < height
                                else full
                            )

                            # Combine distances (minimum distance to any tapered edge)
                            edge_distance = np.minimum.reduce(
                                [
                                    dist_from_left,
                                    dist_from_right,
                                    dist_from_top,
                                    dist_from_bottom,
                                ]
                            )

                            # Convert to weight in (0, 1] with a positive floor
                            # so tapered border pixels never receive zero weight.
                            edge_distance = np.minimum(
                                np.maximum(edge_distance, 0.5), half_overlap
                            )
                            weight = (edge_distance / half_overlap).astype(np.float32)

                        # Always count every processed window in count_accumulator
                        count_accumulator[
                            y_pos : y_pos + h, x_pos : x_pos + w
                        ] += weight

                        # Get masks for predictions above threshold
                        if len(output["scores"]) > 0:
                            # Get all instances that meet confidence threshold
                            keep = output["scores"] > confidence_threshold
                            masks = output["masks"][keep].squeeze(1)

                            # Combine all instances into one mask
                            if len(masks) > 0:
                                combined_mask = torch.max(masks, dim=0)[0] > 0.5
                                combined_mask = (
                                    combined_mask.cpu().numpy().astype(np.float32)
                                )
                                # Crop to actual tile dimensions
                                combined_mask = combined_mask[:h, :w]

                                # Apply weight to prediction
                                weighted_pred = combined_mask * weight

                                # Add to prediction accumulator
                                pred_accumulator[
                                    y_pos : y_pos + h, x_pos : x_pos + w
                                ] += weighted_pred

                    # Reset batch
                    batch_inputs = []
                    batch_positions = []
                    batch_count = 0

                    # Update progress bar
                    pbar.update(len(outputs))

        # Close progress bar
        pbar.close()

        # Calculate final mask by dividing accumulated predictions by counts
        # Handle division by zero
        mask = np.zeros((height, width), dtype=np.uint8)
        valid_pixels = count_accumulator > 0
        if np.any(valid_pixels):
            # Average predictions where we have data
            mask[valid_pixels] = (
                pred_accumulator[valid_pixels] / count_accumulator[valid_pixels] > 0.5
            ).astype(np.uint8)

        # Record time
        inference_time = time.time() - start_time
        logger.info(f"Inference completed in {inference_time:.2f} seconds")

        # Save output
        # Pixels that no window contributed to are 0 but are not predictions
        _clear_predicted_nodata(out_meta, mask[valid_pixels])
        with rasterio.open(output_path, "w", **out_meta) as dst:
            dst.write(mask, 1)

        logger.info(f"Saved prediction to {output_path}")

        return output_path, inference_time


def instance_segmentation_inference_on_geotiff(
    model: torch.nn.Module,
    geotiff_path: str,
    output_path: str,
    window_size: int = 512,
    overlap: int = 256,
    confidence_threshold: float = 0.5,
    nms_threshold: float = 0.3,
    batch_size: int = 4,
    num_channels: int = 3,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Tuple[Dict[str, str], float, List[Dict]]:
    """
    Perform instance segmentation inference on a large GeoTIFF using a
    sliding window approach.

    This function collects all detections first, then applies class-aware
    non-maximum suppression to handle overlapping detections from different
    windows, preventing artifacts. Three single-band rasters are saved:

    - Instance ID raster at ``output_path``.
    - Class label raster at ``output_path`` with a ``_class`` suffix.
    - Confidence score raster at ``output_path`` with a ``_score`` suffix.

    Detections are returned with compact window-sized masks and their
    offsets to avoid materializing full-image arrays per instance.

    The nodata value of the input is kept in the instance and class rasters
    unless a pixel holds that value, which would hide it (for example the
    background when the input nodata is 0). Each raster is checked separately.

    Args:
        model (torch.nn.Module): Trained model for inference.
        geotiff_path (str): Path to input GeoTIFF file.
        output_path (str): Path to save the instance ID raster. Class and
            score rasters are saved alongside with ``_class`` and ``_score``
            suffixes.
        window_size (int): Size of sliding window for inference.
        overlap (int): Overlap between adjacent windows.
        confidence_threshold (float): Confidence threshold for predictions
            (0-1).
        nms_threshold (float): IoU threshold for non-maximum suppression.
            Defaults to 0.3.
        batch_size (int): Batch size for inference.
        num_channels (int): Number of channels to use from the input image.
        device (torch.device, optional): Device to run inference on.
            If None, uses CUDA if available.
        **kwargs: Additional arguments.

    Returns:
        tuple: Tuple of (output_paths_dict, inference_time, detections_list).
            output_paths_dict has keys: ``instance``, ``class_label``,
            ``score``. Each detection is a dict with keys: ``mask``
            (np.ndarray, window-sized), ``mask_offset`` (tuple of
            y, x, h, w), ``score`` (float), ``box`` (list in global
            pixel coords), ``label`` (int), ``instance_id`` (int).
    """
    if device is None:
        device = get_device()

    # Put model in evaluation mode
    model.to(device)
    model.eval()

    # Open the GeoTIFF
    with rasterio.open(geotiff_path) as src:
        # Read metadata
        meta = src.meta
        meta["driver"] = "GTiff"
        height = src.height
        width = src.width

        # Derive sibling file paths for class and score rasters
        base, ext = os.path.splitext(output_path)
        class_path = f"{base}_class{ext}"
        score_path = f"{base}_score{ext}"

        # Store all detections globally for NMS
        all_detections = []

        # Window origins that cover every pixel without repeating a window; an image
        # smaller than the window gets one padded window at the origin.
        y_starts = _sliding_window_starts(height, window_size, overlap)
        x_starts = _sliding_window_starts(width, window_size, overlap)

        total_windows = len(y_starts) * len(x_starts)
        logger.info(
            f"Processing {total_windows} windows with size {window_size}x{window_size} and overlap {overlap}..."
        )

        # Create progress bar
        pbar = tqdm(total=total_windows)

        # Process in batches
        batch_inputs = []
        batch_positions = []
        batch_count = 0

        start_time = time.time()

        # Slide window over the image
        last_i, last_j = len(y_starts) - 1, len(x_starts) - 1
        for i, y in enumerate(y_starts):
            for j, x in enumerate(x_starts):

                # Read window
                window = src.read(window=Window(x, y, window_size, window_size))

                # Check if window is valid
                if window.shape[1] == 0 or window.shape[2] == 0:
                    continue

                # Handle edge cases where window might be smaller than expected
                window, actual_height, actual_width = _pad_window(window, window_size)

                # Convert to [C, H, W] format and normalize
                image = window.astype(np.float32) / 255.0

                # Handle different number of channels
                if image.shape[0] > num_channels:
                    image = image[:num_channels]
                elif image.shape[0] < num_channels:
                    # Pad with zeros if less than expected channels
                    padded = np.zeros(
                        (num_channels, window_size, window_size), dtype=np.float32
                    )
                    padded[: image.shape[0]] = image
                    image = padded

                # Convert to tensor
                image_tensor = torch.tensor(image, device=device)

                # Add to batch
                batch_inputs.append(image_tensor)
                batch_positions.append((y, x, actual_height, actual_width))
                batch_count += 1

                # Process batch when it reaches the batch size or at the end
                if batch_count == batch_size or (i == last_i and j == last_j):
                    # Forward pass
                    with torch.no_grad():
                        outputs = model(batch_inputs)

                    # Process each output in the batch
                    for idx, output in enumerate(outputs):
                        y_pos, x_pos, h, w = batch_positions[idx]

                        # Process each detected instance
                        if len(output["scores"]) > 0:
                            # Get instances that meet confidence threshold
                            keep = output["scores"] > confidence_threshold
                            masks = output["masks"][keep].squeeze(1)
                            scores = output["scores"][keep]
                            boxes = output["boxes"][keep]
                            det_labels = output["labels"][keep]

                            # Convert to global coordinates and store
                            for k in range(len(masks)):
                                mask = masks[k].cpu().numpy() > 0.5
                                score = scores[k].cpu().item()
                                box = boxes[k].cpu().numpy()
                                label = det_labels[k].cpu().item()

                                # Clip box to actual tile dims and skip
                                # if no area remains inside the real region
                                box = box.copy()
                                box[0] = np.clip(box[0], 0, w)
                                box[1] = np.clip(box[1], 0, h)
                                box[2] = np.clip(box[2], 0, w)
                                box[3] = np.clip(box[3], 0, h)
                                if box[2] <= box[0] or box[3] <= box[1]:
                                    continue

                                # Convert box to global coordinates
                                global_box = [
                                    box[0] + x_pos,
                                    box[1] + y_pos,
                                    box[2] + x_pos,
                                    box[3] + y_pos,
                                ]

                                # Store compact mask with offset
                                # (avoids full-image arrays before NMS)
                                all_detections.append(
                                    {
                                        "mask": mask,
                                        "mask_offset": (y_pos, x_pos, h, w),
                                        "score": score,
                                        "box": global_box,
                                        "label": label,
                                    }
                                )

                    # Reset batch
                    batch_inputs = []
                    batch_positions = []
                    batch_count = 0

                    # Update progress bar
                    pbar.update(len(outputs))

        # Close progress bar
        pbar.close()

        logger.info(f"Collected {len(all_detections)} detections before NMS")

        # Apply class-aware Non-Maximum Suppression
        if len(all_detections) > 0:
            # Convert to tensors for NMS
            boxes = torch.tensor(
                [det["box"] for det in all_detections], dtype=torch.float32
            )
            scores = torch.tensor(
                [det["score"] for det in all_detections], dtype=torch.float32
            )
            det_labels = torch.tensor(
                [det["label"] for det in all_detections], dtype=torch.int64
            )

            # Apply class-aware NMS
            keep_indices = torchvision.ops.batched_nms(
                boxes, scores, det_labels, nms_threshold
            )

            # Convert to plain int list for reliable Python list indexing
            keep_indices = keep_indices.cpu().tolist()

            # Keep only the selected detections
            final_detections = [all_detections[i] for i in keep_indices]
            logger.info(f"After NMS: {len(final_detections)} detections")

            # Create final output masks
            class_mask = np.zeros((height, width), dtype=np.uint16)
            instance_mask = np.zeros((height, width), dtype=np.uint32)
            score_mask = np.zeros((height, width), dtype=np.float32)

            # Sort by score (highest first) for consistent ordering
            final_detections.sort(key=lambda x: x["score"], reverse=True)

            # Write raster bands from compact masks using window slices
            # (avoids allocating full-image arrays per detection)
            for instance_id, detection in enumerate(final_detections, 1):
                y_pos, x_pos, h, w = detection["mask_offset"]
                detection["instance_id"] = instance_id

                # Crop mask to actual window dimensions (may differ at edges)
                compact_mask = detection["mask"][:h, :w]

                # Write directly into raster arrays using window slice
                region_inst = instance_mask[y_pos : y_pos + h, x_pos : x_pos + w]
                available = (region_inst == 0) & compact_mask
                class_mask[y_pos : y_pos + h, x_pos : x_pos + w][available] = detection[
                    "label"
                ]
                instance_mask[y_pos : y_pos + h, x_pos : x_pos + w][
                    available
                ] = instance_id
                score_mask[y_pos : y_pos + h, x_pos : x_pos + w][available] = detection[
                    "score"
                ]
        else:
            # No detections found
            class_mask = np.zeros((height, width), dtype=np.uint16)
            instance_mask = np.zeros((height, width), dtype=np.uint32)
            score_mask = np.zeros((height, width), dtype=np.float32)
            final_detections = []

        # Record time
        inference_time = time.time() - start_time
        logger.info(f"Instance segmentation completed in {inference_time:.2f} seconds")
        logger.info(f"Final instances: {len(final_detections)}")

        # Save instance raster (uint32)
        inst_meta = meta.copy()
        inst_meta.update({"count": 1, "dtype": "uint32"})
        _clear_incompatible_nodata(inst_meta, "uint32")
        _clear_predicted_nodata(inst_meta, instance_mask)
        with rasterio.open(output_path, "w", **inst_meta) as dst:
            dst.write(instance_mask, 1)

        # Save class raster (uint16)
        cls_meta = meta.copy()
        cls_meta.update({"count": 1, "dtype": "uint16"})
        _clear_incompatible_nodata(cls_meta, "uint16")
        _clear_predicted_nodata(cls_meta, class_mask)
        with rasterio.open(class_path, "w", **cls_meta) as dst:
            dst.write(class_mask, 1)

        # Save score raster (float32)
        score_meta = meta.copy()
        score_meta.update({"count": 1, "dtype": "float32"})
        with rasterio.open(score_path, "w", **score_meta) as dst:
            dst.write(score_mask, 1)

        output_paths = {
            "instance": output_path,
            "class_label": class_path,
            "score": score_path,
        }
        logger.info(f"Saved instance raster to {output_path}")
        logger.info(f"Saved class raster to {class_path}")
        logger.info(f"Saved score raster to {score_path}")

        return output_paths, inference_time, final_detections


def multiclass_detection_inference_on_geotiff(
    model: torch.nn.Module,
    geotiff_path: str,
    output_path: str,
    class_names: Optional[List[str]] = None,
    window_size: int = 512,
    overlap: int = 256,
    confidence_threshold: float = 0.5,
    nms_threshold: float = 0.3,
    batch_size: int = 4,
    num_channels: int = 3,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Tuple[str, float, List[Dict]]:
    """Perform multi-class object detection inference on a GeoTIFF.

    Unlike inference_on_geotiff which produces a binary mask, and
    instance_segmentation_inference_on_geotiff which produces instance IDs
    without class info, this function preserves both class labels and
    instance IDs in the output.

    The nodata value of the input is kept in the output unless a pixel in either
    band holds that value, which would hide it (for example the background when
    the input nodata is 0). In that case the output has no nodata value.

    Args:
        model (torch.nn.Module): Trained Mask R-CNN model.
        geotiff_path (str): Path to input GeoTIFF file.
        output_path (str): Path to save output raster (2-band: class + instance).
        class_names (list, optional): List of class names (index 0 = background).
        window_size (int): Size of sliding window for inference. Defaults to 512.
        overlap (int): Overlap between adjacent windows. Defaults to 256.
        confidence_threshold (float): Minimum score threshold. Defaults to 0.5.
        nms_threshold (float): IoU threshold for NMS. Defaults to 0.3.
        batch_size (int): Inference batch size. Defaults to 4.
        num_channels (int): Number of input channels. Defaults to 3.
        device (torch.device, optional): Compute device. If None, auto-detected.
        **kwargs: Additional arguments.

    Returns:
        Tuple of (output_path, inference_time, detections_list) where each
        detection is a dict with keys: ``mask`` (np.ndarray, window-sized
        compact boolean mask), ``mask_offset`` (tuple of ``(y, x, h, w)``
        window origin and size), ``score`` (float), ``box`` (list in global
        pixel coords), ``label`` (int), and ``instance_id`` (int).
    """
    if device is None:
        device = get_device()

    model.to(device)
    model.eval()

    with rasterio.open(geotiff_path) as src:
        meta = src.meta
        meta["driver"] = "GTiff"
        height = src.height
        width = src.width

        out_meta = meta.copy()

        all_detections = []

        # Window origins that cover every pixel without repeating a window; also
        # validates 0 <= overlap < window_size.
        y_starts = _sliding_window_starts(height, window_size, overlap)
        x_starts = _sliding_window_starts(width, window_size, overlap)
        total_windows = len(y_starts) * len(x_starts)

        logger.info(
            f"Processing {total_windows} windows with size "
            f"{window_size}x{window_size} and overlap {overlap}..."
        )

        pbar = tqdm(total=total_windows)
        batch_inputs = []
        batch_positions = []
        batch_count = 0
        start_time = time.time()

        last_i, last_j = len(y_starts) - 1, len(x_starts) - 1
        for i, y in enumerate(y_starts):
            for j, x in enumerate(x_starts):
                window = src.read(window=Window(x, y, window_size, window_size))
                if window.shape[1] == 0 or window.shape[2] == 0:
                    continue

                window, actual_height, actual_width = _pad_window(window, window_size)
                image = window.astype(np.float32) / 255.0

                if image.shape[0] > num_channels:
                    image = image[:num_channels]
                elif image.shape[0] < num_channels:
                    padded = np.zeros(
                        (num_channels, window_size, window_size),
                        dtype=np.float32,
                    )
                    padded[: image.shape[0]] = image
                    image = padded

                image_tensor = torch.tensor(image, device=device)
                batch_inputs.append(image_tensor)
                batch_positions.append((y, x, actual_height, actual_width))
                batch_count += 1

                if batch_count == batch_size or (i == last_i and j == last_j):
                    with torch.no_grad():
                        outputs = model(batch_inputs)

                    for idx, output in enumerate(outputs):
                        y_pos, x_pos, h, w = batch_positions[idx]

                        if len(output["scores"]) > 0:
                            keep = output["scores"] > confidence_threshold
                            scores = output["scores"][keep]
                            boxes = output["boxes"][keep]
                            det_labels = output["labels"][keep]
                            has_masks = "masks" in output
                            if has_masks:
                                masks = output["masks"][keep].squeeze(1)

                            for k in range(len(scores)):
                                score = scores[k].cpu().item()
                                box = boxes[k].cpu().numpy().copy()
                                label = det_labels[k].cpu().item()

                                # Clip box to actual tile dims and skip if empty
                                box[0] = np.clip(box[0], 0, w)
                                box[1] = np.clip(box[1], 0, h)
                                box[2] = np.clip(box[2], 0, w)
                                box[3] = np.clip(box[3], 0, h)
                                if box[2] <= box[0] or box[3] <= box[1]:
                                    continue

                                if has_masks:
                                    mask = masks[k].cpu().numpy()[:h, :w] > 0.5
                                else:
                                    # Create box-shaped mask for bbox-only models
                                    mask = np.zeros((h, w), dtype=bool)
                                    bx = box.astype(int)
                                    mask[
                                        max(0, bx[1]) : min(h, bx[3]),
                                        max(0, bx[0]) : min(w, bx[2]),
                                    ] = True

                                global_box = [
                                    box[0] + x_pos,
                                    box[1] + y_pos,
                                    box[2] + x_pos,
                                    box[3] + y_pos,
                                ]

                                all_detections.append(
                                    {
                                        "mask": mask,
                                        "mask_offset": (y_pos, x_pos, h, w),
                                        "score": score,
                                        "box": global_box,
                                        "label": label,
                                    }
                                )

                    batch_inputs = []
                    batch_positions = []
                    batch_count = 0
                    pbar.update(len(outputs))

        pbar.close()
        logger.info(f"Collected {len(all_detections)} detections before NMS")

        # Apply class-aware Non-Maximum Suppression
        if len(all_detections) > 0:
            boxes = torch.tensor(
                [det["box"] for det in all_detections], dtype=torch.float32
            )
            scores = torch.tensor(
                [det["score"] for det in all_detections], dtype=torch.float32
            )
            det_labels = torch.tensor(
                [det["label"] for det in all_detections], dtype=torch.int64
            )

            keep_indices = torchvision.ops.batched_nms(
                boxes, scores, det_labels, nms_threshold
            )
            keep_indices = keep_indices.cpu().tolist()

            final_detections = [all_detections[i] for i in keep_indices]
            logger.info(f"After NMS: {len(final_detections)} detections")

            # Create output rasters (uint8 for class, uint32 for instance)
            class_mask = np.zeros((height, width), dtype=np.uint8)
            instance_mask = np.zeros((height, width), dtype=np.uint32)

            final_detections.sort(key=lambda x: x["score"], reverse=True)

            # Write raster bands from compact masks using window slices
            # (avoids allocating full-image arrays per detection)
            for instance_id, detection in enumerate(final_detections, 1):
                y_pos, x_pos, h, w = detection["mask_offset"]
                detection["instance_id"] = instance_id

                compact_mask = detection["mask"][:h, :w]

                region_inst = instance_mask[y_pos : y_pos + h, x_pos : x_pos + w]
                available = (region_inst == 0) & compact_mask
                class_mask[y_pos : y_pos + h, x_pos : x_pos + w][available] = detection[
                    "label"
                ]
                instance_mask[y_pos : y_pos + h, x_pos : x_pos + w][
                    available
                ] = instance_id
        else:
            class_mask = np.zeros((height, width), dtype=np.uint8)
            instance_mask = np.zeros((height, width), dtype=np.uint32)
            final_detections = []

        inference_time = time.time() - start_time
        logger.info(f"Multi-class detection completed in {inference_time:.2f} seconds")
        logger.info(f"Final detections: {len(final_detections)}")

        if class_names and len(final_detections) > 0:
            from collections import Counter

            label_counts = Counter(d["label"] for d in final_detections)
            for label_id, count in sorted(label_counts.items()):
                name = (
                    class_names[label_id]
                    if label_id < len(class_names)
                    else f"class_{label_id}"
                )
                logger.info(f"  {name}: {count} detections")

        # Write class band as uint8, instance band as uint32
        out_meta.update({"count": 2, "dtype": "uint32"})
        _clear_incompatible_nodata(out_meta, "uint32")
        _clear_predicted_nodata(out_meta, class_mask, instance_mask)
        with rasterio.open(output_path, "w", **out_meta) as dst:
            dst.write(class_mask.astype(np.uint32), 1)
            dst.write(instance_mask, 2)

        logger.info(f"Saved multi-class detection to {output_path}")

        return output_path, inference_time, final_detections


def evaluate_coco_metrics(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    class_names: Optional[List[str]] = None,
    iou_thresholds: Optional[List[float]] = None,
    verbose: bool = True,
) -> Dict[str, float]:
    """Evaluate object detection model using COCO-style metrics.

    Computes AP (Average Precision) at various IoU thresholds for each class
    and mAP (mean AP) across all classes.

    Args:
        model (torch.nn.Module): Trained detection model.
        data_loader (DataLoader): Validation data loader.
        device (torch.device): Compute device.
        class_names (list, optional): List of class names (excluding background).
            Index 0 corresponds to class label 1.
        iou_thresholds (list, optional): IoU thresholds for AP calculation.
            Defaults to [0.5, 0.55, ..., 0.95].
        verbose (bool): Whether to print progress. Defaults to True.

    Returns:
        Dict with keys: 'mAP@0.5', 'mAP@0.75', 'mAP@[0.5:0.95]',
        and per-class 'AP@0.5/<class_name>' entries.
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5 + 0.05 * i for i in range(10)]

    model.eval()

    # Collect all predictions and ground truths
    all_predictions = []  # list of dicts per image
    all_targets = []

    if verbose:
        logger.info("Running inference for evaluation...")

    for images, targets in tqdm(data_loader, disable=not verbose):
        images = [img.to(device) for img in images]

        with torch.no_grad():
            outputs = model(images)

        for output, target in zip(outputs, targets):
            pred = {
                "boxes": output["boxes"].cpu(),
                "scores": output["scores"].cpu(),
                "labels": output["labels"].cpu(),
            }
            gt = {
                "boxes": target["boxes"].cpu(),
                "labels": target["labels"].cpu(),
            }
            all_predictions.append(pred)
            all_targets.append(gt)

    # Determine all class IDs present
    all_class_ids = set()
    for gt in all_targets:
        all_class_ids.update(gt["labels"].tolist())
    for pred in all_predictions:
        all_class_ids.update(pred["labels"].tolist())
    all_class_ids = sorted(all_class_ids)

    def _compute_iou_matrix(boxes1, boxes2):
        """Compute IoU between two sets of boxes."""
        x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
        y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
        x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
        y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])

        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1[:, None] + area2[None, :] - inter

        return inter / (union + 1e-6)

    def _compute_ap(precision, recall):
        """Compute AP using 101-point interpolation (COCO style)."""
        recall_points = torch.linspace(0, 1, 101)
        ap = 0.0
        for r in recall_points:
            prec_at_r = precision[recall >= r]
            if len(prec_at_r) > 0:
                ap += prec_at_r.max().item()
        return ap / 101.0

    results = {}
    # Mean AP at each IoU threshold, averaged below for mAP@[0.5:0.95]
    all_maps = []

    for iou_thresh in iou_thresholds:
        per_class_ap = []

        for class_id in all_class_ids:
            # Gather all predictions and ground truths for this class
            all_scores = []
            all_tp = []
            total_gt = 0

            for pred, gt in zip(all_predictions, all_targets):
                # Filter predictions for this class
                pred_mask = pred["labels"] == class_id
                pred_boxes = pred["boxes"][pred_mask]
                pred_scores = pred["scores"][pred_mask]

                # Filter ground truths for this class
                gt_mask = gt["labels"] == class_id
                gt_boxes = gt["boxes"][gt_mask]
                total_gt += len(gt_boxes)

                if len(pred_boxes) == 0:
                    continue

                # Sort by score (descending)
                sort_idx = torch.argsort(pred_scores, descending=True)
                pred_boxes = pred_boxes[sort_idx]
                pred_scores = pred_scores[sort_idx]

                matched_gt = set()

                for pi in range(len(pred_boxes)):
                    all_scores.append(pred_scores[pi].item())

                    if len(gt_boxes) == 0:
                        all_tp.append(0)
                        continue

                    # As in COCO, match the best-overlapping ground truth
                    # that is not already matched
                    ious = _compute_iou_matrix(pred_boxes[pi : pi + 1], gt_boxes)[0]
                    if matched_gt:
                        ious[list(matched_gt)] = -1.0
                    max_iou, max_idx = ious.max(dim=0)

                    if max_iou.item() >= iou_thresh:
                        all_tp.append(1)
                        matched_gt.add(max_idx.item())
                    else:
                        all_tp.append(0)

            if total_gt == 0:
                continue

            # Sort by score
            if len(all_scores) == 0:
                per_class_ap.append(0.0)
                continue

            sort_idx = sorted(
                range(len(all_scores)),
                key=lambda k: all_scores[k],
                reverse=True,
            )
            tp_sorted = torch.tensor([all_tp[i] for i in sort_idx])

            tp_cumsum = torch.cumsum(tp_sorted, dim=0).float()
            fp_cumsum = torch.cumsum(1 - tp_sorted, dim=0).float()

            precision = tp_cumsum / (tp_cumsum + fp_cumsum)
            recall = tp_cumsum / total_gt

            ap = _compute_ap(precision, recall)
            per_class_ap.append(ap)

            # Store per-class AP at 0.5
            if abs(iou_thresh - 0.5) < 1e-6 and class_names is not None:
                idx = class_id - 1  # class_id is 1-indexed
                name = (
                    class_names[idx]
                    if 0 <= idx < len(class_names)
                    else f"class_{class_id}"
                )
                results[f"AP@0.5/{name}"] = ap

        mean_ap = sum(per_class_ap) / len(per_class_ap) if per_class_ap else 0.0
        all_maps.append(mean_ap)

        if abs(iou_thresh - 0.5) < 1e-6:
            results["mAP@0.5"] = mean_ap
        if abs(iou_thresh - 0.75) < 1e-6:
            results["mAP@0.75"] = mean_ap

    results["mAP@[0.5:0.95]"] = sum(all_maps) / len(all_maps) if all_maps else 0.0

    if verbose:
        logger.info(f"\nEvaluation Results:")
        logger.info(f"  mAP@0.5:        {results.get('mAP@0.5', 0.0):.4f}")
        logger.info(f"  mAP@0.75:       {results.get('mAP@0.75', 0.0):.4f}")
        logger.info(f"  mAP@[0.5:0.95]: {results['mAP@[0.5:0.95]']:.4f}")
        if class_names:
            logger.info(f"\n  Per-class AP@0.5:")
            for key, value in sorted(results.items()):
                if key.startswith("AP@0.5/"):
                    logger.info(f"    {key}: {value:.4f}")

    return results


def object_detection(
    input_path: str,
    output_path: str,
    model_path: str,
    window_size: int = 512,
    overlap: int = 256,
    confidence_threshold: float = 0.5,
    batch_size: int = 4,
    num_channels: int = 3,
    num_classes: int = 2,
    model: Optional[torch.nn.Module] = None,
    pretrained: bool = True,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> None:
    """
    Perform object detection on a GeoTIFF using a pre-trained Mask R-CNN model.

    The nodata value of the input is kept in the output mask
    unless it is also a predicted value, which would hide those pixels.

    Args:
        input_path (str): Path to input GeoTIFF file.
        output_path (str): Path to save output mask GeoTIFF.
        model_path (str): Path to trained model weights.
        window_size (int): Size of sliding window for inference.
        overlap (int): Overlap between adjacent windows.
        confidence_threshold (float): Confidence threshold for predictions (0-1).
        batch_size (int): Batch size for inference.
        num_channels (int): Number of channels in the input image and model.
        num_classes (int): Number of output classes including background. Defaults to 2.
        model (torch.nn.Module, optional): Predefined model. If None, a new model is created.
        pretrained (bool): Whether to use pretrained backbone for model loading.
        device (torch.device, optional): Device to run inference on. If None, uses CUDA if available.
        **kwargs: Additional arguments passed to inference_on_geotiff.

    Returns:
        None: Output mask is saved to output_path.
    """
    # Load your trained model
    if device is None:
        device = get_device()
    if model is None:
        model = get_instance_segmentation_model(
            num_classes=num_classes, num_channels=num_channels, pretrained=pretrained
        )

    if not os.path.exists(model_path):
        try:
            model_path = download_model_from_hf(model_path)
        except Exception as e:
            raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load state dict and handle DataParallel module prefix
    state_dict = _safe_torch_load(model_path, map_location=device)

    # Remove 'module.' prefix if present (from DataParallel training)
    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            key.replace("module.", ""): value for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    inference_on_geotiff(
        model=model,
        geotiff_path=input_path,
        output_path=output_path,
        window_size=window_size,  # Adjust based on your model and memory
        overlap=overlap,  # Overlap to avoid edge artifacts
        confidence_threshold=confidence_threshold,
        batch_size=batch_size,  # Adjust based on your GPU memory
        num_channels=num_channels,
        device=device,
        **kwargs,
    )


def object_detection_batch(
    input_paths: Union[str, List[str]],
    output_dir: str,
    model_path: str,
    filenames: Optional[List[str]] = None,
    window_size: int = 512,
    overlap: int = 256,
    confidence_threshold: float = 0.5,
    batch_size: int = 4,
    model: Optional[torch.nn.Module] = None,
    num_channels: int = 3,
    num_classes: int = 2,
    pretrained: bool = True,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> None:
    """
    Perform object detection on a GeoTIFF using a pre-trained Mask R-CNN model.

    Args:
        input_paths (str or list): Path(s) to input GeoTIFF file(s). Can be a
            single file path (.tif or .tiff, case-insensitive), a directory
            path (all .tif and .tiff files will be processed), or a list of
            file paths.
        output_dir (str): Directory to save output mask GeoTIFF files.
        model_path (str): Path to trained model weights.
        filenames (list, optional): List of output filenames. If None, defaults to
            "<input_filename>_mask.tif" for each input file.
            If provided, must match the number of input files.
        window_size (int): Size of sliding window for inference.
        overlap (int): Overlap between adjacent windows.
        confidence_threshold (float): Confidence threshold for predictions (0-1).
        batch_size (int): Batch size for inference.
        num_channels (int): Number of channels in the input image and model.
        num_classes (int): Number of output classes including background. Defaults to 2.
        model (torch.nn.Module, optional): Predefined model. If None, a new model is created.
        pretrained (bool): Whether to use pretrained backbone for model loading.
        device (torch.device, optional): Device to run inference on. If None, uses CUDA if available.
        **kwargs: Additional arguments passed to inference_on_geotiff.

    Returns:
        None: Output mask is saved to output_path.
    """
    # Load your trained model
    if device is None:
        device = get_device()

    if model is None:
        model = get_instance_segmentation_model(
            num_classes=num_classes, num_channels=num_channels, pretrained=pretrained
        )

    if not os.path.exists(output_dir):
        os.makedirs(os.path.abspath(output_dir), exist_ok=True)

    if not os.path.exists(model_path):
        try:
            model_path = download_model_from_hf(model_path)
        except Exception as e:
            raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load state dict and handle DataParallel module prefix
    state_dict = _safe_torch_load(model_path, map_location=device)

    # Remove 'module.' prefix if present (from DataParallel training)
    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            key.replace("module.", ""): value for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    if isinstance(input_paths, list):
        files = input_paths
    elif isinstance(input_paths, str) and not input_paths.lower().endswith(
        (".tif", ".tiff")
    ):
        files = sorted(
            glob.glob(os.path.join(input_paths, "*.tif"))
            + glob.glob(os.path.join(input_paths, "*.tiff"))
        )
    else:
        files = [input_paths]

    if filenames is None:
        filenames = [
            os.path.join(
                output_dir,
                os.path.splitext(os.path.basename(f))[0] + "_mask.tif",
            )
            for f in files
        ]
    else:
        if len(filenames) != len(files):
            raise ValueError("Number of filenames must match number of input files.")

    for index, file in enumerate(files):
        logger.info(f"Processing file {index + 1}/{len(files)}: {file}")
        inference_on_geotiff(
            model=model,
            geotiff_path=file,
            output_path=filenames[index],
            window_size=window_size,  # Adjust based on your model and memory
            overlap=overlap,  # Overlap to avoid edge artifacts
            confidence_threshold=confidence_threshold,
            batch_size=batch_size,  # Adjust based on your GPU memory
            num_channels=num_channels,
            device=device,
            **kwargs,
        )


NORMALIZATION_FILENAME = "normalization.json"


def _validate_channel_normalization(
    num_channels: int,
    channel_means: Optional[Sequence[float]] = None,
    channel_stds: Optional[Sequence[float]] = None,
    channel_mins: Optional[Sequence[float]] = None,
    channel_maxs: Optional[Sequence[float]] = None,
) -> Optional[Dict[str, Any]]:
    """Validate optional per-channel normalization parameters.

    Returns ``None`` when all parameters are ``None`` (preserving legacy ``/ 255.0``
    normalization), or a normalized configuration dict with ``mode`` set to
    ``"zscore"`` or ``"minmax"``.
    """
    has_zscore = channel_means is not None or channel_stds is not None
    has_minmax = channel_mins is not None or channel_maxs is not None
    if not has_zscore and not has_minmax:
        return None
    if has_zscore and has_minmax:
        raise ValueError(
            "Specify either channel_means/channel_stds or channel_mins/channel_maxs, not both."
        )

    if has_zscore:
        means = (
            [0.0] * num_channels
            if channel_means is None
            else [float(v) for v in channel_means]
        )
        stds = (
            [1.0] * num_channels
            if channel_stds is None
            else [float(v) for v in channel_stds]
        )
        if len(means) != num_channels or len(stds) != num_channels:
            raise ValueError(
                f"channel_means (length {len(means)}) and channel_stds (length {len(stds)}) "
                f"must match num_channels ({num_channels})."
            )
        if not all(math.isfinite(v) for v in means):
            raise ValueError("All channel_means values must be finite.")
        if not all(math.isfinite(v) and v > 0.0 for v in stds):
            raise ValueError("All channel_stds values must be finite and > 0.")
        return {"mode": "zscore", "means": means, "stds": stds}

    mins = (
        [0.0] * num_channels
        if channel_mins is None
        else [float(v) for v in channel_mins]
    )
    maxs = (
        [255.0] * num_channels
        if channel_maxs is None
        else [float(v) for v in channel_maxs]
    )
    if len(mins) != num_channels or len(maxs) != num_channels:
        raise ValueError(
            f"channel_mins (length {len(mins)}) and channel_maxs (length {len(maxs)}) "
            f"must match num_channels ({num_channels})."
        )
    if not all(math.isfinite(v) for v in mins) or not all(
        math.isfinite(v) for v in maxs
    ):
        raise ValueError("All channel_mins and channel_maxs values must be finite.")
    if any(hi <= lo for lo, hi in zip(mins, maxs)):
        raise ValueError(
            "Each channel_maxs value must be strictly greater than its corresponding channel_mins value."
        )
    return {"mode": "minmax", "mins": mins, "maxs": maxs}


def _normalize_image_array(
    image: np.ndarray,
    num_channels: int,
    norm_config: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Adjust channel count, sanitize non-finite values, and normalize a CHW image array."""
    image = np.asarray(image, dtype=np.float32)

    if image.shape[0] > num_channels:
        image = image[:num_channels]
    elif image.shape[0] < num_channels:
        padded = np.zeros(
            (num_channels, image.shape[1], image.shape[2]), dtype=np.float32
        )
        padded[: image.shape[0]] = image
        image = padded

    if not np.all(np.isfinite(image)):
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)

    if norm_config is None:
        return image / 255.0

    mode = norm_config["mode"]
    if mode == "zscore":
        means = np.asarray(norm_config["means"], dtype=np.float32)[:, None, None]
        stds = np.asarray(norm_config["stds"], dtype=np.float32)[:, None, None]
        return (image - means) / stds
    if mode == "minmax":
        mins = np.asarray(norm_config["mins"], dtype=np.float32)[:, None, None]
        maxs = np.asarray(norm_config["maxs"], dtype=np.float32)[:, None, None]
        return np.clip((image - mins) / (maxs - mins), 0.0, 1.0)
    raise ValueError(f"Unsupported normalization mode: {mode!r}")


def _save_normalization_sidecar(
    output_dir: str, norm_config: Optional[Dict[str, Any]]
) -> None:
    """Persist or clear per-channel normalization metadata next to trained checkpoints."""
    sidecar_path = os.path.join(output_dir, NORMALIZATION_FILENAME)
    if norm_config is None:
        if os.path.isfile(sidecar_path):
            os.remove(sidecar_path)
        return
    import json

    tmp_path = f"{sidecar_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(norm_config, f, indent=2)
    os.replace(tmp_path, sidecar_path)


def _resolve_inference_normalization(
    model_path: Union[str, List[str]],
    num_channels: int,
    channel_means: Optional[Sequence[float]] = None,
    channel_stds: Optional[Sequence[float]] = None,
    channel_mins: Optional[Sequence[float]] = None,
    channel_maxs: Optional[Sequence[float]] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve explicit normalization parameters or auto-load normalization.json next to checkpoints."""
    explicit = _validate_channel_normalization(
        num_channels=num_channels,
        channel_means=channel_means,
        channel_stds=channel_stds,
        channel_mins=channel_mins,
        channel_maxs=channel_maxs,
    )
    if explicit is not None:
        return explicit

    import json

    paths = (
        [model_path] if isinstance(model_path, (str, os.PathLike)) else list(model_path)
    )
    configs: List[Optional[Dict[str, Any]]] = []
    for p in paths:
        sidecar = os.path.join(
            os.path.dirname(os.path.abspath(str(p))), NORMALIZATION_FILENAME
        )
        if not os.path.isfile(sidecar):
            configs.append(None)
            continue
        with open(sidecar, "r", encoding="utf-8") as f:
            raw = json.load(f)
        mode = raw.get("mode")
        if mode == "zscore":
            cfg = _validate_channel_normalization(
                num_channels=num_channels,
                channel_means=raw.get("means"),
                channel_stds=raw.get("stds"),
            )
        elif mode == "minmax":
            cfg = _validate_channel_normalization(
                num_channels=num_channels,
                channel_mins=raw.get("mins"),
                channel_maxs=raw.get("maxs"),
            )
        else:
            raise ValueError(f"Unsupported normalization mode in {sidecar}: {mode!r}")
        configs.append(cfg)
    if not configs:
        return None
    first = configs[0]
    if any(cfg != first for cfg in configs[1:]):
        raise ValueError(
            "Ensemble checkpoints have conflicting normalization.json sidecar configs "
            "(including mixing legacy /255.0 checkpoints without a sidecar and normalized "
            "checkpoints); pass explicit channel_means/channel_stds or channel_mins/channel_maxs."
        )
    return first


def compute_channel_stats(
    images_source: Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]],
    num_channels: Optional[int] = None,
    nodata: Optional[float] = None,
) -> Dict[str, List[float]]:
    """Compute per-channel means, stds, mins, and maxs across GeoTIFF or image tiles.

    Non-finite values (NaN/Inf) and raster NoData pixels are excluded per channel.
    Useful for deriving ``channel_means`` / ``channel_stds`` or ``channel_mins`` /
    ``channel_maxs`` for multi-sensor stacks (e.g., 8-bit NAIP + float32 LiDAR DEM/TWI/HAND).

    Args:
        images_source: Directory containing image tiles or a sequence of image file paths.
        num_channels: Number of channels to aggregate. If ``None``, inferred from the first image.
        nodata: Optional NoData value to ignore in addition to each GeoTIFF's declared NoData.

    Returns:
        Dictionary with keys ``"means"``, ``"stds"``, ``"mins"``, and ``"maxs"``.
    """
    exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    if isinstance(images_source, (str, os.PathLike)):
        src_path = os.fspath(images_source)
        if os.path.isdir(src_path):
            image_paths = sorted(
                os.path.join(src_path, f)
                for f in os.listdir(src_path)
                if f.lower().endswith(exts)
            )
        else:
            image_paths = [src_path]
    else:
        image_paths = [os.fspath(p) for p in images_source]

    if not image_paths:
        raise FileNotFoundError("No image files found to compute channel statistics.")

    sum_x: Optional[np.ndarray] = None
    sum_x2: Optional[np.ndarray] = None
    counts: Optional[np.ndarray] = None
    mins: Optional[np.ndarray] = None
    maxs: Optional[np.ndarray] = None
    target_channels: Optional[int] = num_channels

    for path in image_paths:
        if path.lower().endswith((".tif", ".tiff")):
            with rasterio.open(path) as src:
                arr = src.read().astype(np.float64)
                file_nodata = src.nodata
        else:
            with Image.open(path) as img:
                if img.mode != "RGB":
                    img = img.convert("RGB")
                arr = np.transpose(np.asarray(img, dtype=np.float64), (2, 0, 1))
                file_nodata = None

        if target_channels is None:
            target_channels = int(arr.shape[0])
        c_count = target_channels
        if sum_x is None:
            sum_x = np.zeros(c_count, dtype=np.float64)
            sum_x2 = np.zeros(c_count, dtype=np.float64)
            counts = np.zeros(c_count, dtype=np.int64)
            mins = np.full(c_count, np.inf, dtype=np.float64)
            maxs = np.full(c_count, -np.inf, dtype=np.float64)

        limit = min(arr.shape[0], c_count)
        for ch in range(limit):
            band = arr[ch]
            valid = np.isfinite(band)
            if file_nodata is not None and math.isfinite(float(file_nodata)):
                valid &= band != float(file_nodata)
            if nodata is not None and math.isfinite(float(nodata)):
                valid &= band != float(nodata)
            vals = band[valid]
            if vals.size == 0:
                continue
            sum_x[ch] += float(vals.sum())
            sum_x2[ch] += float(np.square(vals).sum())
            counts[ch] += int(vals.size)
            mins[ch] = min(mins[ch], float(vals.min()))
            maxs[ch] = max(maxs[ch], float(vals.max()))

    assert sum_x is not None and sum_x2 is not None and counts is not None
    assert mins is not None and maxs is not None

    out_means: List[float] = []
    out_stds: List[float] = []
    out_mins: List[float] = []
    out_maxs: List[float] = []
    for ch in range(len(counts)):
        if counts[ch] == 0:
            out_means.append(0.0)
            out_stds.append(1.0)
            out_mins.append(0.0)
            out_maxs.append(1.0)
        else:
            mean = sum_x[ch] / counts[ch]
            var = max(sum_x2[ch] / counts[ch] - mean * mean, 0.0)
            std = math.sqrt(var)
            out_means.append(float(mean))
            out_stds.append(float(std if std > 1e-6 else 1.0))
            out_mins.append(float(mins[ch]))
            out_maxs.append(float(maxs[ch]))

    return {
        "means": out_means,
        "stds": out_stds,
        "mins": out_mins,
        "maxs": out_maxs,
    }


class SemanticSegmentationDataset(Dataset):
    """Dataset for semantic segmentation from GeoTIFF, PNG, JPG, and other image formats."""

    def __init__(
        self,
        image_paths: List[str],
        label_paths: List[str],
        transforms: Optional[Callable] = None,
        num_channels: Optional[int] = None,
        target_size: Optional[Tuple[int, int]] = None,
        resize_mode: str = "resize",
        num_classes: int = 2,
        ignore_index: Optional[int] = -100,
        channel_means: Optional[Sequence[float]] = None,
        channel_stds: Optional[Sequence[float]] = None,
        channel_mins: Optional[Sequence[float]] = None,
        channel_maxs: Optional[Sequence[float]] = None,
    ) -> None:
        """
        Initialize dataset for semantic segmentation.

        Args:
            image_paths (list): List of paths to image files (GeoTIFF, PNG, JPG, etc.).
            label_paths (list): List of paths to label files (GeoTIFF, PNG, JPG, etc.).
            transforms (callable, optional): Transformations to apply to images and masks.
            num_channels (int, optional): Number of channels to use from images. If None,
                auto-detected from the first image.
            target_size (tuple, optional): Target size (height, width) for standardizing images.
                If None, images will keep their original sizes.
            resize_mode (str): How to handle size standardization. Options:
                'resize' - Resize images to target_size (may change aspect ratio)
                'pad' - Pad images to target_size (preserves aspect ratio)
            num_classes (int): Number of classes for segmentation. Used for mask normalization.
            ignore_index (int, optional): Label value to preserve as ignored pixels
                during mask normalization and resizing. Defaults to -100.
            channel_means (Sequence[float], optional): Per-channel mean for z-score
                normalization ``(x - mean) / std``. Defaults to None (legacy ``/ 255.0``).
            channel_stds (Sequence[float], optional): Per-channel std for z-score
                normalization. Defaults to None.
            channel_mins (Sequence[float], optional): Per-channel lower bound for min-max
                scaling into ``[0, 1]``. Mutually exclusive with ``channel_means``/``channel_stds``.
            channel_maxs (Sequence[float], optional): Per-channel upper bound for min-max
                scaling into ``[0, 1]``. Mutually exclusive with ``channel_means``/``channel_stds``.
        """
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transforms = transforms
        self.target_size = target_size
        self.resize_mode = resize_mode
        self.num_classes = num_classes
        self.ignore_index = ignore_index

        # Auto-detect the number of channels if not specified
        if num_channels is None:
            self.num_channels = self._get_num_channels(self.image_paths[0])
        else:
            self.num_channels = num_channels

        self.norm_config = _validate_channel_normalization(
            num_channels=self.num_channels,
            channel_means=channel_means,
            channel_stds=channel_stds,
            channel_mins=channel_mins,
            channel_maxs=channel_maxs,
        )

    def _is_geotiff(self, file_path: str) -> bool:
        """Check if file is a GeoTIFF based on extension."""
        return file_path.lower().endswith((".tif", ".tiff"))

    def _get_num_channels(self, image_path: str) -> int:
        """Get number of channels from an image file."""
        if self._is_geotiff(image_path):
            with rasterio.open(image_path) as src:
                return src.count
        else:
            # For standard image formats, use PIL
            with Image.open(image_path) as img:
                if img.mode == "RGB":
                    return 3
                elif img.mode == "RGBA":
                    return 4
                elif img.mode == "L":
                    return 1
                else:
                    # Convert to RGB and return 3 channels
                    return 3

    def _normalize_label_mask(self, label_mask: np.ndarray) -> np.ndarray:
        """Normalize class labels while preserving ignored pixels."""
        label_mask = label_mask.astype(np.int64)
        ignore_mask = None
        if self.ignore_index is not None:
            ignore_mask = label_mask == self.ignore_index

        if self.num_classes == 2:
            # Binary segmentation: clamp negative values to 0 and map positive values to 1
            label_mask = (label_mask > 0).astype(np.int64)
        else:
            # Multi-class segmentation: preserve class IDs and clamp to valid range.
            label_mask = np.clip(label_mask, 0, self.num_classes - 1)

        if ignore_mask is not None:
            label_mask[ignore_mask] = self.ignore_index

        return label_mask

    def _clamp_mask_tensor(self, mask: torch.Tensor) -> torch.Tensor:
        """Clamp resized labels to class range while preserving ignored pixels."""
        ignore_mask = None
        if self.ignore_index is not None:
            ignore_mask = mask == self.ignore_index

        mask = torch.clamp(mask, 0, self.num_classes - 1)

        if ignore_mask is not None:
            mask = mask.clone()
            mask[ignore_mask] = self.ignore_index

        return mask

    def _resize_image_and_mask(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Resize image and mask to target size."""
        if self.target_size is None:
            return image, mask

        target_h, target_w = self.target_size
        mask_pad_value = 0 if self.ignore_index is None else self.ignore_index

        if self.resize_mode == "resize":
            # Direct resize (may change aspect ratio)
            image = F.interpolate(
                image.unsqueeze(0),
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

            mask = (
                F.interpolate(
                    mask.unsqueeze(0).unsqueeze(0).float(),
                    size=(target_h, target_w),
                    mode="nearest",
                )
                .squeeze(0)
                .squeeze(0)
                .long()
            )
            # Clamp valid mask values without converting ignore_index to a class.
            mask = self._clamp_mask_tensor(mask)

        elif self.resize_mode == "pad":
            # Pad to target size (preserves aspect ratio). Pad masks with
            # ignore_index (when set) so newly introduced padding pixels are
            # excluded from loss/metrics rather than being learned as class 0.
            image = self._pad_to_size(image, (target_h, target_w))
            mask = self._pad_to_size(
                mask.unsqueeze(0), (target_h, target_w), pad_value=mask_pad_value
            ).squeeze(0)
            # Clamp valid mask values without converting ignore_index to a class.
            mask = self._clamp_mask_tensor(mask)

        return image, mask

    def _pad_to_size(
        self,
        tensor: torch.Tensor,
        target_size: Tuple[int, int],
        pad_value: float = 0,
    ) -> torch.Tensor:
        """Pad tensor to target size.

        Args:
            tensor: Tensor with shape ``[C, H, W]`` or ``[H, W]``.
            target_size: Target ``(height, width)``.
            pad_value: Fill value used for padded pixels. Defaults to ``0``.
        """
        target_h, target_w = target_size

        if tensor.dim() == 3:  # Image [C, H, W]
            _, h, w = tensor.shape
        elif tensor.dim() == 2:  # Mask [H, W]
            h, w = tensor.shape
        else:
            raise ValueError(f"Unexpected tensor dimensions: {tensor.shape}")

        # Calculate padding
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)

        # Pad equally on both sides
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        # Apply padding (left, right, top, bottom)
        padded = F.pad(
            tensor, (pad_left, pad_right, pad_top, pad_bottom), value=pad_value
        )

        # Crop if tensor is larger than target
        if tensor.dim() == 3:
            padded = padded[:, :target_h, :target_w]
        else:
            padded = padded[:target_h, :target_w]

        return padded

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Load image
        image_path = self.image_paths[idx]
        if self._is_geotiff(image_path):
            # Load GeoTIFF using rasterio
            with rasterio.open(image_path) as src:
                # Read as [C, H, W] format
                image = src.read().astype(np.float32)
        else:
            # Load standard image formats using PIL
            with Image.open(image_path) as img:
                # Convert to RGB if needed
                if img.mode != "RGB":
                    img = img.convert("RGB")
                # Convert to numpy array [H, W, C] then [C, H, W]
                image = np.transpose(np.array(img, dtype=np.float32), (2, 0, 1))

        # Adjust channel count, sanitize non-finite values, and normalize
        image = _normalize_image_array(image, self.num_channels, self.norm_config)

        # Convert to CHW tensor
        image = torch.as_tensor(image, dtype=torch.float32)

        # Load label mask
        label_path = self.label_paths[idx]
        if self._is_geotiff(label_path):
            # Load GeoTIFF label using rasterio
            with rasterio.open(label_path) as src:
                label_mask = src.read(1).astype(np.int64)
        else:
            # Load standard image format label using PIL
            with Image.open(label_path) as img:
                # Convert to grayscale if needed
                if img.mode != "L":
                    img = img.convert("L")
                label_mask = np.array(img, dtype=np.int64)

        # Normalize mask values while preserving ignored/no-data pixels.
        label_mask = self._normalize_label_mask(label_mask)

        # Convert to tensor
        mask = torch.as_tensor(label_mask, dtype=torch.long)

        # Resize image and mask to target size if specified
        image, mask = self._resize_image_and_mask(image, mask)

        # Apply transforms if specified
        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        return image, mask


class SemanticTransforms:
    """Custom transforms for semantic segmentation."""

    def __init__(self, transforms: List[Callable]) -> None:
        self.transforms = transforms

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class SemanticToTensor:
    """Convert numpy.ndarray to tensor for semantic segmentation."""

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return image, mask


class SemanticRandomHorizontalFlip:
    """Random horizontal flip transform for semantic segmentation."""

    def __init__(self, prob: float = 0.5) -> None:
        self.prob = prob

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.prob:
            # Flip image and mask along width dimension
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[1])
        return image, mask


class SemanticRandomVerticalFlip:
    """Random vertical flip transform for semantic segmentation."""

    def __init__(self, prob: float = 0.5) -> None:
        self.prob = prob

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.prob:
            # Flip image and mask along height dimension
            image = torch.flip(image, dims=[1])
            mask = torch.flip(mask, dims=[0])
        return image, mask


class SemanticRandomRotation90:
    """Random 90-degree rotation transform for semantic segmentation."""

    def __init__(self, prob: float = 0.5) -> None:
        self.prob = prob

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.prob:
            # For non-square images, restrict to 180 degrees so H and W do not swap
            if image.shape[1] != image.shape[2]:
                k = 2
            else:
                k = random.randint(1, 3)
            image = torch.rot90(image, k, dims=[1, 2])
            mask = torch.rot90(mask, k, dims=[0, 1])
        return image, mask


class SemanticBrightnessAdjustment:
    """Random brightness adjustment transform for semantic segmentation."""

    def __init__(
        self, brightness_range: Tuple[float, float] = (0.8, 1.2), prob: float = 0.5
    ) -> None:
        """
        Initialize brightness adjustment transform.

        Args:
            brightness_range: Tuple of (min, max) brightness factors.
            prob: Probability of applying the transform.
        """
        self.brightness_range = brightness_range
        self.prob = prob

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.prob:
            # Apply random brightness adjustment
            factor = self.brightness_range[0] + random.random() * (
                self.brightness_range[1] - self.brightness_range[0]
            )
            image = torch.clamp(image * factor, 0, 1)
        return image, mask


class SemanticContrastAdjustment:
    """Random contrast adjustment transform for semantic segmentation."""

    def __init__(
        self, contrast_range: Tuple[float, float] = (0.8, 1.2), prob: float = 0.5
    ) -> None:
        """
        Initialize contrast adjustment transform.

        Args:
            contrast_range: Tuple of (min, max) contrast factors.
            prob: Probability of applying the transform.
        """
        self.contrast_range = contrast_range
        self.prob = prob

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.prob:
            # Apply random contrast adjustment
            factor = self.contrast_range[0] + random.random() * (
                self.contrast_range[1] - self.contrast_range[0]
            )
            mean = image.mean(dim=(1, 2), keepdim=True)
            image = torch.clamp((image - mean) * factor + mean, 0, 1)
        return image, mask


def get_semantic_transform(train: bool, include_photometric: bool = True) -> Any:
    """
    Get transforms for semantic segmentation data augmentation.

    This function returns default data augmentation transforms for training
    semantic segmentation models. The transforms include geometric transformations
    (horizontal/vertical flips, rotations) and photometric adjustments (brightness,
    contrast) that are commonly used in remote sensing tasks.

    Args:
        train (bool): Whether to include training-specific transforms.
            If True, applies augmentations (flips, rotations, and optionally brightness/contrast adjustments).
            If False, only converts to tensor (for validation).
        include_photometric (bool): Whether to include ``[0, 1]``-clamping brightness and
            contrast augmentations during training. Set to ``False`` when using unbounded
            z-score normalization so negative or ``> 1`` values are preserved.

    Returns:
        SemanticTransforms: Composed transforms.

    Example:
        >>> train_transform = get_semantic_transform(train=True)
        >>> val_transform = get_semantic_transform(train=False)
    """
    transforms = []
    transforms.append(SemanticToTensor())

    if train:
        # Geometric transforms - preserve spatial structure
        transforms.append(SemanticRandomHorizontalFlip(0.5))
        transforms.append(SemanticRandomVerticalFlip(0.5))
        transforms.append(SemanticRandomRotation90(0.5))

        if include_photometric:
            # Photometric transforms - improve model robustness for [0, 1] inputs
            transforms.append(
                SemanticBrightnessAdjustment(brightness_range=(0.8, 1.2), prob=0.5)
            )
            transforms.append(
                SemanticContrastAdjustment(contrast_range=(0.8, 1.2), prob=0.5)
            )

    return SemanticTransforms(transforms)


def get_smp_model(
    architecture: str = "unet",
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 3,
    classes: int = 2,
    activation: Optional[str] = None,
    **kwargs: Any,
) -> torch.nn.Module:
    """
    Get a segmentation model from segmentation-models-pytorch using the generic create_model function.

    Args:
        architecture (str): Model architecture (e.g., 'unet', 'deeplabv3', 'deeplabv3plus', 'fpn',
            'pspnet', 'linknet', 'manet', 'pan', 'upernet', etc.). Case insensitive.
        encoder_name (str): Encoder backbone name (e.g., 'resnet34', 'efficientnet-b0', 'mit_b0', etc.).
        encoder_weights (str): Encoder weights ('imagenet' or None).
        in_channels (int): Number of input channels.
        classes (int): Number of output classes.
        activation (str): Activation function for output layer.
        **kwargs: Additional arguments passed to smp.create_model().

    Returns:
        torch.nn.Module: Segmentation model.

    Note:
        This function uses smp.create_model() which supports all architectures available in
        segmentation-models-pytorch, making it future-proof for new model additions.
    """
    if not SMP_AVAILABLE:
        raise ImportError(
            "segmentation-models-pytorch is not installed. "
            "Please install it with: pip install segmentation-models-pytorch"
        )

    try:
        # Use the generic create_model function - supports all SMP architectures
        model = smp.create_model(
            arch=architecture,  # Case insensitive
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            **kwargs,
        )

        # Apply activation if specified (note: activation is handled differently in create_model)
        if activation is not None:
            import warnings

            warnings.warn(
                "The 'activation' parameter is deprecated when using smp.create_model(). "
                "Apply activation manually after model creation if needed.",
                DeprecationWarning,
                stacklevel=2,
            )

        return model

    except Exception as e:
        # Provide helpful error message
        available_archs = []
        try:
            # Try to get available architectures from smp
            if hasattr(smp, "get_available_models"):
                available_archs = smp.get_available_models()
            else:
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
        except Exception:
            available_archs = [
                "unet",
                "fpn",
                "deeplabv3plus",
                "pspnet",
                "linknet",
                "manet",
            ]

        raise ValueError(
            f"Failed to create model with architecture '{architecture}' and encoder '{encoder_name}'. "
            f"Error: {str(e)}. "
            f"Available architectures include: {', '.join(available_archs)}. "
            f"Please check the segmentation-models-pytorch documentation for supported combinations."
        )


def f1_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
    num_classes: Optional[int] = None,
    ignore_index: Optional[int] = None,
) -> float:
    """
    Calculate F1 score (also known as Dice coefficient) for segmentation (binary or multi-class).

    Args:
        pred (torch.Tensor): Predicted mask (probabilities or logits) with shape [C, H, W] or [H, W].
        target (torch.Tensor): Ground truth mask with shape [H, W].
        smooth (float): Smoothing factor to avoid division by zero.
        num_classes (int, optional): Number of classes. If None, auto-detected.
        ignore_index (int, optional): Target value to exclude from scoring.

    Returns:
        float: Mean F1 score across all classes.
    """
    # Convert predictions to class predictions
    if pred.dim() == 3:  # [C, H, W] format
        pred = torch.softmax(pred, dim=0)
        pred_classes = torch.argmax(pred, dim=0)
    elif pred.dim() == 2:  # [H, W] format
        pred_classes = pred
    else:
        raise ValueError(f"Unexpected prediction dimensions: {pred.shape}")

    if ignore_index is not None:
        valid_mask = target != ignore_index
        if not torch.any(valid_mask):
            return 0.0
    else:
        valid_mask = torch.ones_like(target, dtype=torch.bool)

    # Auto-detect number of classes if not provided
    if num_classes is None:
        num_classes = (
            max(pred_classes[valid_mask].max().item(), target[valid_mask].max().item())
            + 1
        )

    # Calculate F1 score for each class and average
    f1_scores = []
    for class_id in range(num_classes):
        if ignore_index is not None and class_id == ignore_index:
            continue

        pred_class = ((pred_classes == class_id) & valid_mask).float()
        target_class = ((target == class_id) & valid_mask).float()

        intersection = (pred_class * target_class).sum()
        union = pred_class.sum() + target_class.sum()

        if union > 0:
            f1 = (2.0 * intersection + smooth) / (union + smooth)
            f1_scores.append(f1.item())

    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def iou_coefficient(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
    num_classes: Optional[int] = None,
    ignore_index: Optional[int] = None,
) -> float:
    """
    Calculate IoU coefficient for segmentation (binary or multi-class).

    Args:
        pred (torch.Tensor): Predicted mask (probabilities or logits) with shape [C, H, W] or [H, W].
        target (torch.Tensor): Ground truth mask with shape [H, W].
        smooth (float): Smoothing factor to avoid division by zero.
        num_classes (int, optional): Number of classes. If None, auto-detected.
        ignore_index (int, optional): Target value to exclude from scoring.

    Returns:
        float: Mean IoU coefficient across all classes.
    """
    # Convert predictions to class predictions
    if pred.dim() == 3:  # [C, H, W] format
        pred = torch.softmax(pred, dim=0)
        pred_classes = torch.argmax(pred, dim=0)
    elif pred.dim() == 2:  # [H, W] format
        pred_classes = pred
    else:
        raise ValueError(f"Unexpected prediction dimensions: {pred.shape}")

    if ignore_index is not None:
        valid_mask = target != ignore_index
        if not torch.any(valid_mask):
            return 0.0
    else:
        valid_mask = torch.ones_like(target, dtype=torch.bool)

    # Auto-detect number of classes if not provided
    if num_classes is None:
        num_classes = (
            max(pred_classes[valid_mask].max().item(), target[valid_mask].max().item())
            + 1
        )

    # Calculate IoU for each class and average
    iou_scores = []
    for class_id in range(num_classes):
        if ignore_index is not None and class_id == ignore_index:
            continue

        pred_class = ((pred_classes == class_id) & valid_mask).float()
        target_class = ((target == class_id) & valid_mask).float()

        intersection = (pred_class * target_class).sum()
        union = pred_class.sum() + target_class.sum() - intersection

        if union > 0:
            iou = (intersection + smooth) / (union + smooth)
            iou_scores.append(iou.item())

    return sum(iou_scores) / len(iou_scores) if iou_scores else 0.0


def precision_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
    num_classes: Optional[int] = None,
    ignore_index: Optional[int] = None,
) -> float:
    """
    Calculate precision score for segmentation (binary or multi-class).

    Precision = TP / (TP + FP), where:
    - TP (True Positives): Correctly predicted positive pixels
    - FP (False Positives): Incorrectly predicted positive pixels

    Args:
        pred (torch.Tensor): Predicted mask (probabilities or logits) with shape [C, H, W] or [H, W].
        target (torch.Tensor): Ground truth mask with shape [H, W].
        smooth (float): Smoothing factor to avoid division by zero.
        num_classes (int, optional): Number of classes. If None, auto-detected.
        ignore_index (int, optional): Target value to exclude from scoring.

    Returns:
        float: Mean precision score across all classes.
    """
    # Convert predictions to class predictions
    if pred.dim() == 3:  # [C, H, W] format
        pred = torch.softmax(pred, dim=0)
        pred_classes = torch.argmax(pred, dim=0)
    elif pred.dim() == 2:  # [H, W] format
        pred_classes = pred
    else:
        raise ValueError(f"Unexpected prediction dimensions: {pred.shape}")

    if ignore_index is not None:
        valid_mask = target != ignore_index
        if not torch.any(valid_mask):
            return 0.0
    else:
        valid_mask = torch.ones_like(target, dtype=torch.bool)

    # Auto-detect number of classes if not provided
    if num_classes is None:
        num_classes = (
            max(pred_classes[valid_mask].max().item(), target[valid_mask].max().item())
            + 1
        )

    # Calculate precision for each class and average
    precision_scores = []
    for class_id in range(num_classes):
        if ignore_index is not None and class_id == ignore_index:
            continue

        pred_class = ((pred_classes == class_id) & valid_mask).float()
        target_class = ((target == class_id) & valid_mask).float()

        true_positives = (pred_class * target_class).sum()
        predicted_positives = pred_class.sum()

        if predicted_positives > 0:
            precision = (true_positives + smooth) / (predicted_positives + smooth)
            precision_scores.append(precision.item())

    return sum(precision_scores) / len(precision_scores) if precision_scores else 0.0


def recall_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
    num_classes: Optional[int] = None,
    ignore_index: Optional[int] = None,
) -> float:
    """
    Calculate recall score (also known as sensitivity) for segmentation (binary or multi-class).

    Recall = TP / (TP + FN), where:
    - TP (True Positives): Correctly predicted positive pixels
    - FN (False Negatives): Incorrectly predicted negative pixels

    Args:
        pred (torch.Tensor): Predicted mask (probabilities or logits) with shape [C, H, W] or [H, W].
        target (torch.Tensor): Ground truth mask with shape [H, W].
        smooth (float): Smoothing factor to avoid division by zero.
        num_classes (int, optional): Number of classes. If None, auto-detected.
        ignore_index (int, optional): Target value to exclude from scoring.

    Returns:
        float: Mean recall score across all classes.
    """
    # Convert predictions to class predictions
    if pred.dim() == 3:  # [C, H, W] format
        pred = torch.softmax(pred, dim=0)
        pred_classes = torch.argmax(pred, dim=0)
    elif pred.dim() == 2:  # [H, W] format
        pred_classes = pred
    else:
        raise ValueError(f"Unexpected prediction dimensions: {pred.shape}")

    if ignore_index is not None:
        valid_mask = target != ignore_index
        if not torch.any(valid_mask):
            return 0.0
    else:
        valid_mask = torch.ones_like(target, dtype=torch.bool)

    # Auto-detect number of classes if not provided
    if num_classes is None:
        num_classes = (
            max(pred_classes[valid_mask].max().item(), target[valid_mask].max().item())
            + 1
        )

    # Calculate recall for each class and average
    recall_scores = []
    for class_id in range(num_classes):
        if ignore_index is not None and class_id == ignore_index:
            continue

        pred_class = ((pred_classes == class_id) & valid_mask).float()
        target_class = ((target == class_id) & valid_mask).float()

        true_positives = (pred_class * target_class).sum()
        actual_positives = target_class.sum()

        if actual_positives > 0:
            recall = (true_positives + smooth) / (actual_positives + smooth)
            recall_scores.append(recall.item())

    return sum(recall_scores) / len(recall_scores) if recall_scores else 0.0


def train_semantic_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    device: torch.device,
    epoch: int,
    criterion: Any,
    print_freq: int = 10,
    verbose: bool = True,
    use_amp: bool = False,
    grad_accum_steps: int = 1,
    scaler: Optional[Any] = None,
) -> float:
    """
    Train the semantic segmentation model for one epoch.

    Args:
        model (torch.nn.Module): The model to train.
        optimizer (torch.optim.Optimizer): The optimizer to use.
        data_loader (torch.utils.data.DataLoader): DataLoader for training data.
        device (torch.device): Device to train on.
        epoch (int): Current epoch number.
        criterion: Loss function.
        print_freq (int): How often to print progress.
        verbose (bool): Whether to print detailed progress.
        use_amp (bool): Enable automatic mixed precision autocast. Defaults to False.
        grad_accum_steps (int): Number of micro-batches to accumulate before
            stepping the optimizer. Defaults to 1.
        scaler (GradScaler, optional): Optional GradScaler for CUDA FP16 AMP.

    Returns:
        float: Average loss for the epoch.
    """
    grad_accum_steps = _validate_grad_accum_steps(grad_accum_steps)
    model.train()
    total_loss = 0.0
    actual_batches = 0
    try:
        total_steps: Optional[int] = len(data_loader)
    except TypeError:
        total_steps = None

    start_time = time.time()
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0

    def _step_semantic_accum(count: int) -> None:
        if scaler is not None:
            scaler.unscale_(optimizer)
            if count < grad_accum_steps:
                scale_fix = grad_accum_steps / float(count)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale_fix)
            scaler.step(optimizer)
            scaler.update()
        else:
            if count < grad_accum_steps:
                scale_fix = grad_accum_steps / float(count)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale_fix)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    for i, (images, targets) in enumerate(data_loader):
        # Move images and targets to device
        images = images.to(device)
        targets = targets.to(device)

        # Forward pass
        with _make_amp_context(device, use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)

        # Backward pass
        scaled_loss = loss / grad_accum_steps
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        accum_count += 1
        actual_batches += 1
        if accum_count >= grad_accum_steps:
            _step_semantic_accum(accum_count)
            accum_count = 0

        # Track unscaled loss
        total_loss += loss.item()

        # Print progress
        if i % print_freq == 0:
            elapsed_time = time.time() - start_time
            if verbose:
                batch_label = (
                    f"{i + 1}/{total_steps}" if total_steps is not None else f"{i + 1}"
                )
                logger.info(
                    f"Epoch: {epoch + 1}, Batch: {batch_label}, Loss: {loss.item():.4f}, Time: {elapsed_time:.2f}s"
                )
            start_time = time.time()

    # Flush any remaining partial accumulation window after iteration
    if accum_count > 0:
        _step_semantic_accum(accum_count)

    # Calculate average loss
    avg_loss = total_loss / max(actual_batches, 1)
    return avg_loss


def evaluate_semantic(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    criterion: Any,
    num_classes: int = 2,
    ignore_index: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluate the semantic segmentation model on the validation set.

    Args:
        model (torch.nn.Module): The model to evaluate.
        data_loader (torch.utils.data.DataLoader): DataLoader for validation data.
        device (torch.device): Device to evaluate on.
        criterion: Loss function.
        num_classes (int): Number of classes for evaluation metrics.
        ignore_index (int, optional): Target value to exclude from scoring.

    Returns:
        dict: Evaluation metrics including loss, IoU, F1, precision, and recall.
    """
    model.eval()

    total_loss = 0
    num_batches = len(data_loader)
    # Pool counts over the whole loader (dataset-level mIoU) instead of
    # averaging per-image scores, so empty tiles do not inflate the result.
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)

    with torch.no_grad():
        for images, targets in data_loader:
            # Move to device
            images = images.to(device)
            targets = targets.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()

            if outputs.shape[1] != num_classes:
                raise ValueError(
                    f"Model output channels ({outputs.shape[1]}) do not match "
                    f"num_classes ({num_classes})."
                )
            pred_classes = torch.argmax(outputs, dim=1)
            valid = (targets >= 0) & (targets < num_classes)
            if ignore_index is not None:
                valid &= targets != ignore_index
            idx = targets[valid].long() * num_classes + pred_classes[valid].long()
            confusion += torch.bincount(idx, minlength=num_classes**2).reshape(
                num_classes, num_classes
            )

    # Calculate metrics from pooled per-class counts (rows: target, cols: pred)
    # Move to CPU first: MPS does not support float64
    confusion = confusion.cpu().double()
    tp = confusion.diag()
    fp = confusion.sum(dim=0) - tp
    fn = confusion.sum(dim=1) - tp

    # Use a single present-class mask (any ground-truth or predicted pixels)
    # across all four metrics so unpredicted ground-truth classes score 0 for
    # precision rather than being dropped from the mean.
    present = (tp + fp + fn) > 0
    if ignore_index is not None and 0 <= ignore_index < num_classes:
        # An in-range ignore_index is not a scored class (as in iou_coefficient)
        present[ignore_index] = False

    def _mean_over_present(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
        if not torch.any(present):
            return 0.0
        denom = denominator[present]
        safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        scores = torch.where(denom > 0, numerator[present] / safe_denom, 0.0)
        return scores.mean().item()

    avg_loss = total_loss / num_batches
    avg_iou = _mean_over_present(tp, tp + fp + fn)
    avg_f1 = _mean_over_present(2 * tp, 2 * tp + fp + fn)
    avg_precision = _mean_over_present(tp, tp + fp)
    avg_recall = _mean_over_present(tp, tp + fn)

    return {
        "loss": avg_loss,
        "F1": avg_f1,
        "IoU": avg_iou,
        "Precision": avg_precision,
        "Recall": avg_recall,
    }


# Bumped when the validation IoU used for model selection changes meaning
_VAL_IOU_VERSION = 2


def train_segmentation_model(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    input_format: str = "directory",
    architecture: str = "unet",
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    num_channels: int = 3,
    num_classes: int = 2,
    batch_size: int = 8,
    num_epochs: int = 50,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    seed: int = 42,
    val_split: float = 0.2,
    print_freq: int = 10,
    verbose: bool = True,
    save_best_only: bool = True,
    plot_curves: bool = False,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
    resume_training: bool = False,
    target_size: Optional[Tuple[int, int]] = None,
    resize_mode: str = "resize",
    num_workers: Optional[int] = None,
    early_stopping_patience: Optional[int] = None,
    train_transforms: Optional[Callable] = None,
    val_transforms: Optional[Callable] = None,
    loss_fn: Optional[torch.nn.Module] = None,
    class_weights: Optional[List[float]] = None,
    ignore_index: Optional[int] = -100,
    freeze_encoder: bool = False,
    train_indices: Optional[List[int]] = None,
    val_indices: Optional[List[int]] = None,
    k_folds: Optional[int] = None,
    fold_groups: Optional[List[str]] = None,
    only_fold: Optional[int] = None,
    overwrite: bool = False,
    monitor: str = "val_iou",
    channel_means: Optional[Sequence[float]] = None,
    channel_stds: Optional[Sequence[float]] = None,
    channel_mins: Optional[Sequence[float]] = None,
    channel_maxs: Optional[Sequence[float]] = None,
    use_amp: bool = False,
    grad_accum_steps: int = 1,
    resume_from: Optional[str] = None,
    **kwargs: Any,
) -> Optional[Dict[str, Any]]:
    """
    Train a semantic segmentation model for object detection using segmentation-models-pytorch.

    This function trains a semantic segmentation model for object detection (e.g., building detection)
    using models from the segmentation-models-pytorch library. Unlike instance segmentation (Mask R-CNN),
    this approach treats the task as pixel-level binary classification.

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
        architecture (str): Model architecture ('unet', 'deeplabv3', 'deeplabv3plus', 'fpn',
            'pspnet', 'linknet', 'manet'). Defaults to 'unet'.
        encoder_name (str): Encoder backbone name (e.g., 'resnet34', 'resnet50', 'efficientnet-b0').
            Defaults to 'resnet34'.
        encoder_weights (str): Encoder pretrained weights ('imagenet' or None). Defaults to 'imagenet'.
        num_channels (int): Number of input channels. Defaults to 3.
        num_classes (int): Number of output classes (typically 2 for binary segmentation). Defaults to 2.
        batch_size (int): Batch size for training. Defaults to 8.
        num_epochs (int): Number of training epochs. Defaults to 50.
        learning_rate (float): Initial learning rate. Defaults to 0.001.
        weight_decay (float): Weight decay for optimizer. Defaults to 1e-4.
        seed (int): Random seed for reproducibility. Defaults to 42.
        val_split (float): Validation fraction for single-split training. Defaults
            to 0.2. Ignored with k_folds or explicit train_indices/val_indices.
        print_freq (int): Frequency of printing training progress. Defaults to 10.
        verbose (bool): If True, prints detailed training progress. Defaults to True.
        save_best_only (bool): If True, only saves the best model. Otherwise saves all checkpoints.
            Defaults to True.
        plot_curves (bool): If True, plots training curves. Defaults to False.
        device (torch.device): Device to train on. If None, uses CUDA if available.
        checkpoint_path (str, optional): Path to a checkpoint file to load for resuming training.
            If provided, will load model weights and optionally optimizer/scheduler state.
        resume_training (bool): If True and checkpoint_path is provided, will resume training
            from the checkpoint including optimizer and scheduler state. Defaults to False.
        target_size (tuple, optional): Target size (height, width) for standardizing images.
            If None, the function will automatically detect if images have varying sizes and set
            a default target_size of (512, 512) to prevent batching errors. To disable automatic
            resizing, set this parameter explicitly. Example: (512, 512). Defaults to None.
        resize_mode (str): How to handle size standardization when target_size is specified.
            'resize' - Resize images to target_size (may change aspect ratio)
            'pad' - Pad images to target_size (preserves aspect ratio). Defaults to 'resize'.
        num_workers (int): Number of workers for data loading. If None, uses 0 on macOS and Windows, 8 otherwise.
            Both image and mask should be torch.Tensor objects. The image tensor is expected to be in
            CHW format (channels, height, width), and the mask tensor in HW format (height, width).
            If None, uses default transforms (horizontal flip with 0.5 probability). Defaults to None.
        val_transforms (callable, optional): Custom transforms for validation data.
            Should be a callable that accepts (image, mask) tensors and returns transformed (image, mask).
            The image tensor is expected to be in CHW format (channels, height, width), and the mask tensor in HW format (height, width).
            Both image and mask should be torch.Tensor objects. If None, uses default transforms
            (horizontal flip with 0.5 probability). Defaults to None.
        val_transforms (callable, optional): Custom transforms for validation data.
            Should be a callable that accepts (image, mask) tensors and returns transformed (image, mask).
            If None, uses default transforms (no augmentation). Defaults to None.
        loss_fn (torch.nn.Module, optional): Custom loss function. When provided,
            this overrides class_weights and ignore_index. You can pass any
            PyTorch loss module, including ``DiceLoss``, ``TverskyLoss``, or
            ``UnifiedFocalLoss`` from ``geoai.landcover_train``. Defaults to None.
        class_weights (list, optional): Per-class weights for CrossEntropyLoss
            (e.g., ``[0.5, 2.0]`` for a 2-class problem). Ignored when *loss_fn*
            is provided. Defaults to None.
        ignore_index (int, optional): Target value that is ignored by the default
            CrossEntropyLoss. Ignored when *loss_fn* is provided.
            Set to None to disable ignore-index handling in label normalization,
            loss, and metrics. Defaults to -100 (PyTorch default).
        freeze_encoder (bool): If True, freeze the encoder parameters so only the
            decoder is trained. Useful for fine-tuning on small datasets to prevent
            overfitting. Defaults to False.
        train_indices (list of int, optional): Explicit training positions in the
            discovered image/label lists. Provide together with val_indices to
            bypass the random split. Directory-format lists are sorted. Subsets
            must be non-empty, unique, in range, and disjoint; omitted positions
            are unused, allowing a separate held-out test fold.
        val_indices (list of int, optional): Explicit validation positions in the
            same lists. When both index lists are supplied, val_split is ignored.
        k_folds (int, optional): Run reproducible k-fold cross-validation instead
            of one random split. Each fold gets a fresh model and its own output
            directory. Train on K-1 folds and use the remaining fold for
            validation, checkpoint selection, early stopping, and OOF scoring.
            The held-out fraction is approximately 1/K; val_split is ignored.
            Prints split counts per fold; verbose=True
            also lists tile filenames and per-fold OOF metrics. Full image/mask
            paths are recorded in each fold's split.json. Returns a summary
            dictionary. Defaults to None.
        fold_groups (list of str, optional): Site/scene identifiers in discovered
            file order. Groups stay together in each train/validation split.
            Requires k_folds. Directory-format images and masks must have matching
            stems for built-in CV.
        only_fold (int, optional): Train one zero-based fold in k-fold mode.
            Compatible results from other folds are retained when overwrite=True.
        overwrite (bool): Allow k-fold output in a non-empty experiment directory.
            Changed experiment identities cannot be mixed during single-fold reruns.
        monitor (str): Checkpoint and early-stopping criterion: 'val_iou' maximizes
            validation IoU (default), while 'val_loss' minimizes validation loss.
            In CV mode this metric is measured on the held-out validation fold,
            which is also used for OOF scoring; this is not an independent test.
        **kwargs: Additional arguments passed to smp.create_model().
    Returns:
        dict or None: K-fold summary when k_folds is supplied; otherwise None.
            K-fold directories contain the usual best_model.pth,
            training_history.pth, and held-out predictions/ files. The experiment
            root contains kfold_manifest.json and kfold_summary.json.
            When every fold completes, ensemble_model_paths contains each fold's
            selected checkpoint for probability-averaged deployment inference.

    Raises:
        ImportError: If segmentation-models-pytorch is not installed.
        FileNotFoundError: If input directories don't exist or contain no matching files.
        ValueError: If fold options, explicit splits, or monitor are invalid, or
            k-fold training requests fewer than one epoch.
    """
    # Capture the training recipe before local variables are introduced.
    training_options = locals().copy()
    for option in (
        "k_folds",
        "fold_groups",
        "only_fold",
        "overwrite",
    ):
        training_options.pop(option)

    import datetime
    from pathlib import Path
    from .cross_validation import _write_json

    if not SMP_AVAILABLE:
        raise ImportError(
            "segmentation-models-pytorch is not installed. "
            "Please install it with: pip install segmentation-models-pytorch"
        )

    grad_accum_steps = _validate_grad_accum_steps(grad_accum_steps)

    if resume_from is not None:
        if checkpoint_path is not None and os.path.abspath(
            checkpoint_path
        ) != os.path.abspath(resume_from):
            raise ValueError(
                "Pass either resume_from or checkpoint_path, not two different paths."
            )
        checkpoint_path = resume_from
        resume_training = True

    if monitor not in ("val_iou", "val_loss"):
        raise ValueError("monitor must be 'val_iou' or 'val_loss'.")

    if k_folds is None and (
        fold_groups is not None or only_fold is not None or overwrite
    ):
        raise ValueError("fold_groups, only_fold, and overwrite require k_folds.")
    if k_folds is not None:
        if (
            isinstance(num_epochs, bool)
            or not isinstance(num_epochs, int)
            or num_epochs < 1
        ):
            raise ValueError("num_epochs must be a positive integer in k-fold mode.")
        if train_indices is not None or val_indices is not None:
            raise ValueError("k_folds cannot be combined with explicit split indices.")
        if resume_training or resume_from is not None:
            raise ValueError(
                "resume_training is not supported in k-fold mode; use only_fold to rerun a fold."
            )

    # Set random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Create output directory
    os.makedirs(os.path.abspath(output_dir), exist_ok=True)

    # Get device
    if device is None:
        device = get_device()
    logger.info(f"Using device: {device}")

    # Validate input paths before proceeding
    _validate_training_paths(images_dir, labels_dir, output_dir, input_format)

    # Get all image and label files based on input format
    if input_format.lower() == "coco":
        # Parse COCO format annotations
        if verbose:
            logger.info(f"Loading COCO format annotations from {labels_dir}")
        # For COCO format, labels_dir is path to instances.json
        # Labels are typically in a "labels" directory parallel to "annotations"
        coco_root = os.path.dirname(os.path.dirname(labels_dir))  # Go up two levels
        labels_directory = os.path.join(coco_root, "labels")
        image_files, label_files = parse_coco_annotations(
            labels_dir, images_dir, labels_directory
        )
    elif input_format.lower() == "yolo":
        # Parse YOLO format annotations
        if verbose:
            logger.info(f"Loading YOLO format data from {images_dir}")
        image_files, label_files = parse_yolo_annotations(images_dir)
    else:
        # Default: directory format
        # Support multiple image formats: GeoTIFF, PNG, JPG, JPEG, TIF, TIFF
        image_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
        label_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")

        image_files = sorted(
            [
                os.path.join(images_dir, f)
                for f in os.listdir(images_dir)
                if f.lower().endswith(image_extensions)
            ]
        )
        label_files = sorted(
            [
                os.path.join(labels_dir, f)
                for f in os.listdir(labels_dir)
                if f.lower().endswith(label_extensions)
            ]
        )

        # Ensure matching files
        if len(image_files) != len(label_files):
            logger.warning(
                "Warning: Number of image files and label files don't match!"
            )
            # Find matching files by basename
            basenames = [os.path.basename(f) for f in image_files]
            label_files = [
                os.path.join(labels_dir, os.path.basename(f))
                for f in image_files
                if os.path.exists(os.path.join(labels_dir, os.path.basename(f)))
            ]
            image_files = [
                f
                for f, b in zip(image_files, basenames)
                if os.path.exists(os.path.join(labels_dir, b))
            ]
            logger.info(f"Using {len(image_files)} matching files")

    logger.info(
        f"Found {len(image_files)} image files and {len(label_files)} label files"
    )

    if len(image_files) == 0:
        raise FileNotFoundError("No matching image and label files found")

    if k_folds is not None:
        return _train_segmentation_kfold(
            image_files,
            label_files,
            training_options,
            k_folds,
            fold_groups,
            only_fold,
            overwrite,
        )

    # Respect caller-supplied folds instead of independently splitting again.
    if (train_indices is None) != (val_indices is None):
        raise ValueError("Provide both train_indices and val_indices, or neither.")
    if train_indices is None:
        train_imgs, val_imgs, train_labels, val_labels = train_test_split(
            image_files, label_files, test_size=val_split, random_state=seed
        )
    else:
        from .cross_validation import _validate_split_indices

        train_indices, val_indices = _validate_split_indices(
            len(image_files), train_indices, val_indices
        )
        train_imgs = [image_files[i] for i in train_indices]
        train_labels = [label_files[i] for i in train_indices]
        val_imgs = [image_files[i] for i in val_indices]
        val_labels = [label_files[i] for i in val_indices]

    logger.info(
        f"Training on {len(train_imgs)} images, validating on {len(val_imgs)} images"
    )

    # Auto-detect image sizes and set target_size if needed
    if target_size is None:
        logger.info("Checking image sizes for compatibility...")

        # Sample a few images to check size consistency
        sample_images = train_imgs[: min(5, len(train_imgs))]
        image_sizes = []

        for img_path in sample_images:
            try:
                if img_path.lower().endswith((".tif", ".tiff")):
                    with rasterio.open(img_path) as src:
                        height, width = src.height, src.width
                else:
                    with Image.open(img_path) as img:
                        width, height = img.size
                image_sizes.append((height, width))
            except Exception as e:
                logger.warning(f"Warning: Could not read image {img_path}: {e}")
                continue

        # Check if all images have the same size
        if len(image_sizes) == 0:
            logger.info(
                "Warning: Could not read any sample images. Setting target_size to (512, 512) as a safe default."
            )
            target_size = (512, 512)
        else:
            unique_sizes = set(image_sizes)
            if len(unique_sizes) > 1:
                logger.info(
                    f"Warning: Found images with different sizes: {list(unique_sizes)}"
                )
                logger.info(
                    "Setting target_size to (512, 512) to standardize image dimensions."
                )
                logger.info("This will resize all images to 512x512 pixels.")
                logger.info(
                    "To use a different size, set target_size parameter explicitly."
                )
                target_size = (512, 512)
            else:
                logger.info(f"All sampled images have the same size: {image_sizes[0]}")
                logger.info("No resizing needed.")

    norm_config = _validate_channel_normalization(
        num_channels=num_channels,
        channel_means=channel_means,
        channel_stds=channel_stds,
        channel_mins=channel_mins,
        channel_maxs=channel_maxs,
    )

    # Create datasets
    # Use custom transforms if provided, otherwise use default transforms
    # Omit [0, 1]-clamping photometric augmentations for unbounded z-score normalization
    include_photometric = norm_config is None or norm_config["mode"] != "zscore"
    train_transform = (
        train_transforms
        if train_transforms is not None
        else get_semantic_transform(train=True, include_photometric=include_photometric)
    )
    val_transform = (
        val_transforms
        if val_transforms is not None
        else get_semantic_transform(train=False)
    )

    train_dataset = SemanticSegmentationDataset(
        train_imgs,
        train_labels,
        transforms=train_transform,
        num_channels=num_channels,
        target_size=target_size,
        resize_mode=resize_mode,
        num_classes=num_classes,
        ignore_index=ignore_index,
        channel_means=channel_means,
        channel_stds=channel_stds,
        channel_mins=channel_mins,
        channel_maxs=channel_maxs,
    )
    val_dataset = SemanticSegmentationDataset(
        val_imgs,
        val_labels,
        transforms=val_transform,
        num_channels=num_channels,
        target_size=target_size,
        resize_mode=resize_mode,
        num_classes=num_classes,
        ignore_index=ignore_index,
        channel_means=channel_means,
        channel_stds=channel_stds,
        channel_mins=channel_mins,
        channel_maxs=channel_maxs,
    )

    # Create data loaders
    # Use num_workers=0 on macOS and Windows to avoid multiprocessing issues
    # Windows often has issues with multiprocessing in Jupyter notebooks
    # Increase num_workers for better data loading performance
    if num_workers is None:
        num_workers = 0 if platform.system() in ["Darwin", "Windows"] else 8

    try:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        # Test the data loader by loading one batch to catch size mismatch errors early
        logger.info("Testing data loader...")
        try:
            next(iter(train_loader))
            logger.info("Data loader test passed.")
        except RuntimeError as e:
            if "stack expects each tensor to be equal size" in str(e):
                raise RuntimeError(
                    "Images have different sizes and cannot be batched together. "
                    "Please set target_size parameter to standardize image dimensions. "
                    "Example: target_size=(512, 512). "
                    f"Original error: {str(e)}"
                ) from e
            else:
                raise

    except Exception as e:
        if "stack expects each tensor to be equal size" in str(e):
            raise RuntimeError(
                "Images have different sizes and cannot be batched together. "
                "Please set target_size parameter to standardize image dimensions. "
                "Example: target_size=(512, 512). "
                f"Original error: {str(e)}"
            ) from e
        else:
            raise

    # Initialize model
    model = get_smp_model(
        architecture=architecture,
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=num_channels,
        classes=num_classes,
        activation=None,  # We'll apply softmax later
        **kwargs,
    )
    model.to(device)

    # Enable multi-GPU training if multiple GPUs are available and training on CUDA
    if torch.device(device).type == "cuda" and torch.cuda.device_count() > 1:
        logger.info(f"Using {torch.cuda.device_count()} GPUs for training")
        model = torch.nn.DataParallel(model)

    class _SafeCrossEntropyLoss(torch.nn.Module):
        """CrossEntropyLoss that returns graph-connected 0.0 when all targets are ignored."""

        def __init__(self, weight=None, ignore_index=-100):
            super().__init__()
            self._ce = torch.nn.CrossEntropyLoss(
                weight=weight, ignore_index=ignore_index
            )
            self.ignore_index = ignore_index

        def forward(self, logits, targets):
            if self.ignore_index is not None and not torch.any(
                targets != self.ignore_index
            ):
                return logits.sum() * 0.0
            return self._ce(logits, targets)

    # Set up loss function
    if loss_fn is not None:
        criterion = loss_fn.to(device)
    elif class_weights is not None:
        if len(class_weights) != num_classes:
            raise ValueError(
                f"class_weights length ({len(class_weights)}) must match "
                f"num_classes ({num_classes})"
            )
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
        if ignore_index is None:
            criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)
        else:
            criterion = _SafeCrossEntropyLoss(
                weight=weight_tensor, ignore_index=ignore_index
            )
    else:
        if ignore_index is None:
            criterion = torch.nn.CrossEntropyLoss()
        else:
            criterion = _SafeCrossEntropyLoss(ignore_index=ignore_index)

    # Save the first finite validation score, including zero-valued fold reruns.
    best_iou = float("-inf")
    best_val_loss = float("inf")
    best_score = float("inf") if monitor == "val_loss" else float("-inf")
    best_epoch = None
    train_losses = []
    val_losses = []
    val_ious = []
    val_f1s = []
    val_precisions = []
    val_recalls = []
    start_epoch = 0
    epochs_without_improvement = 0
    checkpoint = None

    # Load checkpoint if provided
    if checkpoint_path is not None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        logger.info(f"Loading checkpoint from: {checkpoint_path}")
        try:
            checkpoint = _safe_torch_load(checkpoint_path, map_location=device)

            raw_state = (
                checkpoint["model_state_dict"]
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
                else checkpoint
            )
            target_model = (
                model.module if isinstance(model, torch.nn.DataParallel) else model
            )
            normalized_state = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in raw_state.items()
            }
            target_model.load_state_dict(normalized_state)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                logger.info("Loaded model weights from checkpoint")
            else:
                logger.info("Loaded model weights only")

        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint: {str(e)}")

    # Freeze encoder if requested (for fine-tuning)
    if freeze_encoder:
        if checkpoint_path is None:
            logger.warning(
                "freeze_encoder=True but no checkpoint_path provided. "
                "Freezing encoder on a randomly initialized model is not recommended."
            )
        base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
        if hasattr(base_model, "encoder"):
            for param in base_model.encoder.parameters():
                param.requires_grad = False
            frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            logger.info(
                f"Encoder frozen: {frozen:,}/{total:,} parameters frozen "
                f"({frozen / total * 100:.1f}%)"
            )
        else:
            logger.warning("Model does not have an encoder attribute to freeze.")

    # Set up optimizer (uses only trainable parameters when encoder is frozen)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # Set up learning rate scheduler and optional AMP GradScaler
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    scaler = _make_grad_scaler(device, use_amp)

    # Resume training state from checkpoint if requested
    if resume_training and checkpoint_path is not None:
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            if checkpoint.get("monitor", "val_iou") != monitor:
                raise ValueError(
                    "Resuming training requires the same monitor as the checkpoint."
                )
            start_epoch = checkpoint.get("epoch", 0) + 1
            best_iou = checkpoint.get("best_iou", 0)
            best_val_loss = checkpoint.get("best_val_loss", float("inf"))
            best_score = checkpoint.get(
                "best_score", best_val_loss if monitor == "val_loss" else best_iou
            )
            best_epoch = checkpoint.get("best_epoch")
            epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)
            if checkpoint.get("val_iou_version") != _VAL_IOU_VERSION:
                # Older checkpoints stored a per-image mean IoU, which is not
                # comparable with the pooled IoU used now.
                logger.warning(
                    "Checkpoint predates pooled validation IoU; "
                    "resetting the best-IoU baseline."
                )
                best_iou = float("-inf")
                if monitor == "val_iou":
                    best_score = float("-inf")
                    best_epoch = None
                    # The saved counter was measured against the old IoU too.
                    epochs_without_improvement = 0

            # Load optimizer state if available
            if "optimizer_state_dict" in checkpoint:
                try:
                    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                except Exception:
                    logger.warning(
                        "Could not load optimizer state (parameter groups may have "
                        "changed due to encoder freezing). Using fresh optimizer."
                    )

            # Load scheduler state if available
            if "scheduler_state_dict" in checkpoint:
                lr_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            # Load AMP GradScaler state if available
            if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])

            # Load training history if available
            if "train_losses" in checkpoint:
                train_losses = checkpoint["train_losses"]
            if "val_losses" in checkpoint:
                val_losses = checkpoint["val_losses"]
            if "val_ious" in checkpoint:
                val_ious = checkpoint["val_ious"]
            if "val_f1s" in checkpoint:
                val_f1s = checkpoint["val_f1s"]
            # Also check for old val_dices format for backward compatibility
            elif "val_dices" in checkpoint:
                val_f1s = checkpoint["val_dices"]
            if "val_precisions" in checkpoint:
                val_precisions = checkpoint["val_precisions"]
            if "val_recalls" in checkpoint:
                val_recalls = checkpoint["val_recalls"]

            logger.info(f"Resuming training from epoch {start_epoch}")
            logger.info("Previous best %s: %.4f", monitor, best_score)
        else:
            logger.warning(
                "resume_training=True but checkpoint does not contain training "
                "state (optimizer, scheduler, epoch). Only model weights were "
                "loaded. Training will start from epoch 0 with a fresh optimizer."
            )

    logger.info(f"Starting training with {architecture} + {encoder_name}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,} (trainable: {trainable:,})")
    if start_epoch > 0:
        logger.info(f"Resuming from epoch {start_epoch}/{num_epochs}")

    # Training loop
    for epoch in range(start_epoch, num_epochs):
        # Train one epoch
        train_loss = train_semantic_one_epoch(
            model,
            optimizer,
            train_loader,
            device,
            epoch,
            criterion,
            print_freq,
            verbose,
            use_amp=use_amp,
            grad_accum_steps=grad_accum_steps,
            scaler=scaler,
        )
        train_losses.append(train_loss)

        # Evaluate on validation set
        eval_metrics = evaluate_semantic(
            model,
            val_loader,
            device,
            criterion,
            num_classes=num_classes,
            ignore_index=ignore_index,
        )
        val_losses.append(eval_metrics["loss"])
        val_ious.append(eval_metrics["IoU"])
        val_f1s.append(eval_metrics["F1"])
        val_precisions.append(eval_metrics["Precision"])
        val_recalls.append(eval_metrics["Recall"])

        # Update learning rate
        lr_scheduler.step(eval_metrics["loss"])

        # Print metrics
        logger.info(
            f"Epoch {epoch+1}/{num_epochs}: "
            f"Train Loss: {train_loss:.4f}, "
            f"Val Loss: {eval_metrics['loss']:.4f}, "
            f"Val IoU: {eval_metrics['IoU']:.4f}, "
            f"Val F1: {eval_metrics['F1']:.4f}, "
            f"Val Precision: {eval_metrics['Precision']:.4f}, "
            f"Val Recall: {eval_metrics['Recall']:.4f}"
        )

        # The selected criterion controls both checkpointing and early stopping.
        score = float(eval_metrics["loss" if monitor == "val_loss" else "IoU"])
        if not np.isfinite(score):
            raise RuntimeError(f"Non-finite validation metric: {monitor}={score}.")
        best_iou = max(best_iou, eval_metrics["IoU"])
        best_val_loss = min(best_val_loss, eval_metrics["loss"])
        improved = score < best_score if monitor == "val_loss" else score > best_score
        model_to_save = (
            model.module if isinstance(model, torch.nn.DataParallel) else model
        )
        should_early_stop = False
        if improved:
            best_score = score
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            logger.info("Saving best model with %s: %.4f", monitor, best_score)
            torch.save(
                model_to_save.state_dict(), os.path.join(output_dir, "best_model.pth")
            )
            _save_normalization_sidecar(output_dir, norm_config)
            _write_json(
                Path(output_dir) / "model_selection.json",
                {
                    "monitor": monitor,
                    "mode": "min" if monitor == "val_loss" else "max",
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "val_loss": float(eval_metrics["loss"]),
                    "val_iou": float(eval_metrics["IoU"]),
                },
            )
        else:
            epochs_without_improvement += 1
            if (
                early_stopping_patience is not None
                and epochs_without_improvement >= early_stopping_patience
            ):
                logger.info(
                    f"\nEarly stopping triggered after {epochs_without_improvement} epochs without improvement"
                )
                logger.info("Best %s: %.4f (epoch %s)", monitor, best_score, best_epoch)
                should_early_stop = True

        # Build resumable checkpoint payload
        resume_payload = {
            "epoch": epoch,
            "model_state_dict": model_to_save.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": lr_scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_iou": best_iou,
            "best_val_loss": best_val_loss,
            "monitor": monitor,
            "val_iou_version": _VAL_IOU_VERSION,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "architecture": architecture,
            "encoder_name": encoder_name,
            "num_channels": num_channels,
            "num_classes": num_classes,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "val_ious": val_ious,
            "val_f1s": val_f1s,
            "val_precisions": val_precisions,
            "val_recalls": val_recalls,
        }
        _atomic_torch_save(
            resume_payload, os.path.join(output_dir, "last_checkpoint.pth")
        )

        # Save checkpoint every 10 epochs (if not save_best_only)
        if not save_best_only and ((epoch + 1) % 10 == 0 or epoch == num_epochs - 1):
            torch.save(
                resume_payload,
                os.path.join(output_dir, f"checkpoint_epoch_{epoch+1}.pth"),
            )

        if should_early_stop:
            break

    # Save final model
    final_model_to_save = (
        model.module if isinstance(model, torch.nn.DataParallel) else model
    )
    torch.save(
        final_model_to_save.state_dict(), os.path.join(output_dir, "final_model.pth")
    )
    _save_normalization_sidecar(output_dir, norm_config)

    # Save training history
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_ious": val_ious,
        "val_f1s": val_f1s,
        "val_precisions": val_precisions,
        "val_recalls": val_recalls,
        "monitor": monitor,
        "best_score": best_score,
        "best_epoch": best_epoch,
    }
    torch.save(history, os.path.join(output_dir, "training_history.pth"))

    # Save training summary
    with open(
        os.path.join(output_dir, "training_summary.txt"), "w", encoding="utf-8"
    ) as f:
        f.write(
            f"Training completed on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        f.write(f"Architecture: {architecture}\n")
        f.write(f"Encoder: {encoder_name}\n")
        f.write(f"Total epochs: {num_epochs}\n")
        f.write(f"Best validation IoU: {best_iou:.4f}\n")
        f.write(f"Best validation loss: {best_val_loss:.4f}\n")
        f.write(f"Checkpoint criterion: {monitor}\n")
        f.write(f"Selected epoch: {best_epoch}\n")
        f.write(f"Selected score: {best_score:.4f}\n")
        f.write(f"Final validation IoU: {val_ious[-1]:.4f}\n")
        f.write(f"Final validation F1: {val_f1s[-1]:.4f}\n")
        f.write(f"Final validation Precision: {val_precisions[-1]:.4f}\n")
        f.write(f"Final validation Recall: {val_recalls[-1]:.4f}\n")
        f.write(f"Final validation loss: {val_losses[-1]:.4f}\n")

    logger.info(
        "Training complete! Best %s: %.4f (epoch %s)", monitor, best_score, best_epoch
    )
    logger.info(f"Models saved to {output_dir}")

    # Plot training curves
    if plot_curves:
        try:
            plt.figure(figsize=(15, 5))

            plt.subplot(1, 3, 1)
            plt.plot(train_losses, label="Train Loss")
            plt.plot(val_losses, label="Val Loss")
            plt.title("Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.grid(True)

            plt.subplot(1, 3, 2)
            plt.plot(val_ious, label="Val IoU")
            plt.title("IoU Score")
            plt.xlabel("Epoch")
            plt.ylabel("IoU")
            plt.legend()
            plt.grid(True)

            plt.subplot(1, 3, 3)
            plt.plot(val_f1s, label="Val F1")
            plt.title("F1 Score")
            plt.xlabel("Epoch")
            plt.ylabel("F1")
            plt.legend()
            plt.grid(True)

            plt.tight_layout()
            plt.savefig(
                os.path.join(output_dir, "training_curves.png"),
                dpi=150,
                bbox_inches="tight",
            )
            logger.info(
                f"Training curves saved to {os.path.join(output_dir, 'training_curves.png')}"
            )
            plt.close()
        except Exception as e:
            logger.info(f"Could not save training curves: {e}")


def _serialize_training_option(value: Any, _seen: Optional[set[int]] = None) -> Any:
    """Describe training configuration without process-specific object addresses.

    Functions record their qualified names, defaults, and closure values;
    callable instances record their qualified types and configuration fields.
    Modules record only their names, without traversing package namespaces.
    Arrays/tensors retain their values and dtype. Unsupported or cyclic state
    raises rather than silently treating different recipes as identical.
    """
    import functools
    import inspect
    import types

    if isinstance(value, np.generic):
        scalar = value.item()
        if isinstance(scalar, np.generic):
            raise TypeError(
                f"Unsupported training configuration scalar: {value.dtype}."
            )
        return _serialize_training_option(scalar, _seen)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (torch.device, torch.dtype, np.dtype)):
        return str(value)
    if isinstance(value, types.ModuleType):
        return {"module": value.__name__}

    seen = set() if _seen is None else _seen
    if id(value) in seen:
        raise ValueError(
            "Cyclic training configuration cannot be recorded for k-fold reruns."
        )
    seen.add(id(value))
    try:

        def serialize(item: Any) -> Any:
            """Serialize one child while tracking the current ancestor chain."""
            return _serialize_training_option(item, seen)

        if isinstance(value, (list, tuple)):
            return [serialize(item) for item in value]
        if isinstance(value, dict):
            if any(
                key is not None and not isinstance(key, (str, int, float, bool))
                for key in value
            ):
                raise TypeError(
                    "Training configuration dictionaries require primitive keys."
                )
            return {str(key): serialize(item) for key, item in value.items()}
        kind = type(value)
        qualified_type = f"{kind.__module__}.{kind.__qualname__}"
        if isinstance(value, (np.ndarray, torch.Tensor)):
            array = value.detach().cpu() if isinstance(value, torch.Tensor) else value
            return {
                "type": qualified_type,
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "values": serialize(array.tolist()),
            }
        if isinstance(value, (set, frozenset)):
            import json

            items = [serialize(item) for item in value]
            return {
                "type": qualified_type,
                "values": sorted(
                    items, key=lambda item: json.dumps(item, sort_keys=True)
                ),
            }
        if isinstance(value, functools.partial):
            return {
                "type": qualified_type,
                "function": serialize(value.func),
                "args": serialize(value.args),
                "keywords": serialize(value.keywords),
            }
        if inspect.isclass(value):
            return {"type": f"{value.__module__}.{value.__qualname__}"}
        if inspect.isroutine(value):
            result = {"callable": f"{value.__module__}.{value.__qualname__}"}
            for name, state in (
                ("defaults", getattr(value, "__defaults__", None)),
                ("kwdefaults", getattr(value, "__kwdefaults__", None)),
            ):
                if state is not None:
                    result[name] = serialize(state)
            closure = getattr(value, "__closure__", None)
            if closure:
                result["closure"] = {
                    name: serialize(cell.cell_contents)
                    for name, cell in zip(value.__code__.co_freevars, closure)
                }
            if inspect.ismethod(value):
                result["self"] = serialize(value.__self__)
            return result
        state = dict(vars(value)) if hasattr(value, "__dict__") else {}
        has_slots = False
        for cls in kind.__mro__:
            slots = cls.__dict__.get("__slots__", ())
            has_slots |= bool(slots)
            for name in (slots,) if isinstance(slots, str) else slots:
                if name.startswith("__") and not name.endswith("__"):
                    class_name = cls.__name__.lstrip("_")
                    if class_name:
                        name = f"_{class_name}{name}"
                if name not in ("__dict__", "__weakref__") and hasattr(value, name):
                    state[name] = getattr(value, name)
        if hasattr(value, "__dict__") or has_slots:
            return {"type": qualified_type, "state": serialize(state)}
        raise TypeError(f"Unsupported training configuration type: {qualified_type}.")
    finally:
        seen.remove(id(value))


def _train_segmentation_kfold(
    image_files: List[str],
    label_files: List[str],
    training_options: Dict[str, Any],
    k_folds: int,
    groups: Optional[List[str]],
    only_fold: Optional[int],
    overwrite: bool,
) -> Dict[str, Any]:
    """Run the existing semantic trainer and public batch inference per fold."""
    import copy
    import gc
    import json
    import textwrap
    from pathlib import Path

    from .cross_validation import (
        metrics_from_counts,
        run_kfold,
        update_counts,
        validate_paired_files,
    )

    options = training_options
    seed = options["seed"]
    if options["num_classes"] < 2:
        raise ValueError("k-fold segmentation requires num_classes >= 2.")
    if options["input_format"].lower() == "directory":
        validate_paired_files(
            {"images": image_files, "labels": label_files},
            index_fn=lambda p: Path(p).stem,
        )

    metadata = {
        key: _serialize_training_option(value)
        for key, value in options.items()
        if key not in ("output_dir", "train_indices", "val_indices", "val_split")
    }
    metadata["selection"] = f"best fold {options['monitor']}"
    metadata["validation_strategy"] = "held_out_fold"

    def train_fold(fold_idx, train_indices, val_indices, fold_dir):
        """Fit one fresh model, infer its held-out tiles, and return OOF counts."""
        split = {
            "fit_indices": train_indices,
            "held_out_indices": val_indices,
        }
        roles = (
            ("fit", "Training (weight updates)", train_indices),
            (
                "held_out",
                "Validation / OOF (checkpoint selection and evaluation)",
                val_indices,
            ),
        )
        for key, _, indices in roles:
            split[f"{key}_indices"] = list(indices)
            split[f"{key}_files"] = [
                str(Path(image_files[i]).resolve()) for i in indices
            ]
            split[f"{key}_label_files"] = [
                str(Path(label_files[i]).resolve()) for i in indices
            ]
            if groups is not None:
                split[f"{key}_groups"] = [groups[i] for i in indices]
        split_path = fold_dir / "split.json"
        split_path.write_text(json.dumps(split, indent=2), encoding="utf-8")
        print(f"\nFold {fold_idx + 1}/{k_folds} tile allocation:", flush=True)
        print(
            f"  Checkpoint criterion: {options['monitor']}; "
            f"early-stopping patience: {options['early_stopping_patience']}",
            flush=True,
        )
        for _, title, indices in roles:
            print(
                f"  {title}: {len(indices)}/{len(image_files)} tiles "
                f"({100 * len(indices) / len(image_files):.1f}%)",
                flush=True,
            )
            if options["verbose"]:
                names = ", ".join(f"[{i}] {Path(image_files[i]).name}" for i in indices)
                print(
                    textwrap.indent(textwrap.fill(names, width=100), "    "), flush=True
                )
                if groups is not None:
                    print(
                        f"    Groups: {', '.join(sorted({groups[i] for i in indices}))}",
                        flush=True,
                    )
        print(f"  Full image/mask paths and indices: {split_path}", flush=True)
        fold_options = copy.deepcopy(options)
        fold_options.update(fold_options.pop("kwargs"))
        fold_options.update(
            output_dir=str(fold_dir),
            train_indices=train_indices,
            val_indices=val_indices,
            seed=seed + fold_idx,
        )
        train_segmentation_model(**fold_options)
        model_path = fold_dir / "best_model.pth"
        if not model_path.is_file():
            raise RuntimeError(f"No best checkpoint was saved in {fold_dir}.")
        prediction_dir = fold_dir / "predictions"
        if options["verbose"]:
            print(
                f"\nFold {fold_idx + 1}/{k_folds}: predicting and scoring only the "
                f"{len(val_indices)} held-out validation tiles with {model_path}",
                flush=True,
            )
        semantic_segmentation_batch(
            input_dir=options["images_dir"],
            output_dir=str(prediction_dir),
            input_files=split["held_out_files"],
            model_path=str(model_path),
            architecture=options["architecture"],
            encoder_name=options["encoder_name"],
            num_channels=options["num_channels"],
            num_classes=options["num_classes"],
            batch_size=options["batch_size"],
            device=options["device"],
            quiet=True,
            model_kwargs=options["kwargs"],
            raise_on_error=True,
            channel_means=options.get("channel_means"),
            channel_stds=options.get("channel_stds"),
            channel_mins=options.get("channel_mins"),
            channel_maxs=options.get("channel_maxs"),
        )
        targets = [1] if options["num_classes"] == 2 else range(options["num_classes"])
        counts = {f"class_{c}": {} for c in targets}
        normalizer = SemanticSegmentationDataset(
            [],
            [],
            num_channels=options["num_channels"],
            num_classes=options["num_classes"],
            ignore_index=options["ignore_index"],
        )
        for i in val_indices:
            extension = (
                ".tif"
                if Path(image_files[i]).suffix.lower() in (".tif", ".tiff")
                else ".png"
            )
            prediction_path = (
                prediction_dir / f"{Path(image_files[i]).stem}_mask{extension}"
            )
            if Path(label_files[i]).suffix.lower() in (".tif", ".tiff"):
                with rasterio.open(label_files[i]) as src:
                    raw_target = src.read(1)
                    valid = (src.read_masks(1) > 0) & np.isfinite(raw_target)
            else:
                # Match the dataset's grayscale conversion, including palette
                # and RGB masks; rasterio reads palette indices instead.
                with Image.open(label_files[i]) as src:
                    raw_target = np.asarray(src.convert("L"))
                valid = np.isfinite(raw_target)
            target = normalizer._normalize_label_mask(raw_target)
            if options["ignore_index"] is not None:
                valid &= target != options["ignore_index"]
            with rasterio.open(prediction_path) as src:
                prediction = src.read(1)
            if options["num_classes"] == 2:
                # Standard image inference writes 0/255 PNGs; GeoTIFFs use 0/1.
                prediction = (prediction > 0).astype(np.uint8)
            for c in targets:
                update_counts(
                    counts[f"class_{c}"], prediction == c, target == c, valid=valid
                )
        if options["verbose"]:
            for target_name, target_counts in counts.items():
                scores = metrics_from_counts(target_counts)
                print(
                    f"  Fold {fold_idx + 1}/{k_folds} OOF {target_name}: "
                    f"IoU={scores['iou']:.4f}, F1={scores['f1']:.4f}, "
                    f"precision={scores['precision']:.4f}, recall={scores['recall']:.4f}; "
                    f"TP={scores['tp']}, FP={scores['fp']}, "
                    f"FN={scores['fn']}, TN={scores['tn']}",
                    flush=True,
                )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        result = {
            "oof": counts,
            "output_dir": str(fold_dir),
            "model_path": str(model_path),
            "prediction_dir": str(prediction_dir),
            "monitor": options["monitor"],
        }
        selection_path = fold_dir / "model_selection.json"
        if selection_path.is_file():
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            result.update({key: selection[key] for key in ("best_score", "best_epoch")})
        return result

    summary = run_kfold(
        len(image_files),
        k_folds,
        seed,
        options["output_dir"],
        train_fold,
        groups=groups,
        sample_names=[str(Path(p).resolve()) for p in image_files],
        metadata=metadata,
        only_fold=only_fold,
        overwrite=overwrite,
    )
    summary["monitor"] = options["monitor"]
    summary["validation_strategy"] = "held_out_fold"
    summary["ensemble_model_paths"] = (
        [fold["model_path"] for fold in summary["per_fold"]]
        if summary["complete"]
        else []
    )
    from .cross_validation import SUMMARY_NAME, _write_json

    _write_json(
        Path(options["output_dir"]).expanduser().resolve() / SUMMARY_NAME, summary
    )
    return summary


def semantic_inference_on_geotiff(
    model: torch.nn.Module,
    geotiff_path: str,
    output_path: str,
    window_size: int = 512,
    overlap: int = 256,
    batch_size: int = 4,
    num_channels: int = 3,
    num_classes: int = 2,
    device: Optional[torch.device] = None,
    probability_path: Optional[str] = None,
    probability_threshold: Optional[float] = None,
    save_class_probabilities: bool = False,
    quiet: bool = False,
    channel_means: Optional[Sequence[float]] = None,
    channel_stds: Optional[Sequence[float]] = None,
    channel_mins: Optional[Sequence[float]] = None,
    channel_maxs: Optional[Sequence[float]] = None,
    **kwargs: Any,
) -> Tuple[str, float]:
    """
    Perform semantic segmentation inference on a large GeoTIFF using a sliding window approach.

    The nodata value of the input is kept in the output unless a pixel is
    predicted as that value, which would hide it (for example class 0 when
    the input nodata is 0). In that case the output has no nodata value.
    Probability rasters keep the input value.

    Args:
        model (torch.nn.Module): Trained semantic segmentation model.
        geotiff_path (str): Path to input GeoTIFF file.
        output_path (str): Path to save output mask GeoTIFF.
        window_size (int): Size of sliding window for inference.
        overlap (int): Overlap between adjacent windows.
        batch_size (int): Batch size for inference.
        num_channels (int): Number of channels to use from the input image.
        num_classes (int): Number of classes in the model output.
        device (torch.device, optional): Device to run inference on.
        probability_path (str, optional): Path to save probability map. If provided,
            the normalized class probabilities will be saved as a multi-band raster.
        probability_threshold (float, optional): Probability threshold for binary classification.
            Only used when num_classes=2. If provided, pixels with class 1 probability >= threshold
            are classified as class 1, otherwise class 0. If None (default), uses argmax.
        save_class_probabilities (bool): If True and probability_path is provided, saves each
            class probability as a separate single-band file. Defaults to False.
        quiet (bool): If True, suppress progress bar. Defaults to False.
        **kwargs: Additional arguments.

    Returns:
        tuple: Tuple containing output path and inference time in seconds.
    """
    if device is None:
        device = get_device()

    norm_config = _validate_channel_normalization(
        num_channels=num_channels,
        channel_means=channel_means,
        channel_stds=channel_stds,
        channel_mins=channel_mins,
        channel_maxs=channel_maxs,
    )

    # Put model in evaluation mode
    model.to(device)
    model.eval()

    # Open the GeoTIFF
    with rasterio.open(geotiff_path) as src:
        # Read metadata
        meta = src.meta
        meta["driver"] = "GTiff"
        height = src.height
        width = src.width

        # Update metadata for output raster
        out_meta = meta.copy()
        out_meta.update({"count": 1, "dtype": "uint8"})
        _clear_incompatible_nodata(out_meta, "uint8")

        # Initialize accumulator arrays for multi-class probability blending
        # We'll accumulate probabilities for each class and then take argmax
        prob_accumulator = np.zeros((num_classes, height, width), dtype=np.float32)
        count_accumulator = np.zeros((height, width), dtype=np.float32)

        # Window origins that cover every pixel without repeating a window; an image
        # smaller than the window gets one padded window at the origin.
        y_starts = _sliding_window_starts(height, window_size, overlap)
        x_starts = _sliding_window_starts(width, window_size, overlap)

        total_windows = len(y_starts) * len(x_starts)
        if not quiet:
            logger.info(f"Processing {total_windows} windows...")

        if not quiet:
            pbar = tqdm(total=total_windows)
        else:
            pbar = None

        batch_inputs = []
        batch_positions = []
        batch_count = 0

        start_time = time.time()

        last_i, last_j = len(y_starts) - 1, len(x_starts) - 1
        for i, y in enumerate(y_starts):
            for j, x in enumerate(x_starts):

                # Read window
                window = src.read(window=Window(x, y, window_size, window_size))

                if window.shape[1] == 0 or window.shape[2] == 0:
                    continue

                # Normalize real pixels first so zero-padded edge pixels remain 0.0
                image = _normalize_image_array(window, num_channels, norm_config)
                image, current_height, current_width = _pad_window(image, window_size)

                # Convert to tensor
                image_tensor = torch.tensor(image, device=device)

                # Add to batch
                batch_inputs.append(image_tensor)
                batch_positions.append((y, x, current_height, current_width))
                batch_count += 1

                # Process batch
                if batch_count == batch_size or (i == last_i and j == last_j):
                    with torch.no_grad():
                        batch_tensor = torch.stack(batch_inputs)
                        outputs = model(batch_tensor)

                        # Apply softmax to get class probabilities
                        probs = torch.softmax(outputs, dim=1)

                    # Process each output in the batch
                    for idx, prob in enumerate(probs):
                        y_pos, x_pos, h, w = batch_positions[idx]

                        # Create weight matrix for blending, preserving full weight
                        # on outer raster boundaries
                        weight = _compute_window_weight(
                            h, w, y_pos, x_pos, height, width, overlap
                        )

                        # Convert probabilities to numpy [C, H, W] - crop to actual size
                        prob_np = prob.cpu().numpy()[:, :h, :w]

                        # Accumulate weighted probabilities for each class
                        y_slice = slice(y_pos, y_pos + h)
                        x_slice = slice(x_pos, x_pos + w)

                        # Add weighted probabilities for each class
                        for class_idx in range(num_classes):
                            prob_accumulator[class_idx, y_slice, x_slice] += (
                                prob_np[class_idx] * weight
                            )

                        # Update weight accumulator
                        count_accumulator[y_slice, x_slice] += weight

                    # Reset batch
                    batch_inputs = []
                    batch_positions = []
                    batch_count = 0
                    if pbar is not None:
                        pbar.update(len(probs))

        if pbar is not None:
            pbar.close()

        # Calculate final mask by taking argmax of accumulated probabilities
        mask = np.zeros((height, width), dtype=np.uint8)
        valid_pixels = count_accumulator > 0

        if np.any(valid_pixels):
            # Normalize accumulated probabilities by weights
            normalized_probs = np.zeros_like(prob_accumulator)
            for class_idx in range(num_classes):
                normalized_probs[class_idx, valid_pixels] = (
                    prob_accumulator[class_idx, valid_pixels]
                    / count_accumulator[valid_pixels]
                )

            # Apply threshold for binary classification or use argmax
            if probability_threshold is not None and num_classes == 2:
                # Use threshold: classify as class 1 if probability >= threshold
                mask[valid_pixels] = (
                    normalized_probs[1, valid_pixels] >= probability_threshold
                ).astype(np.uint8)
                if not quiet:
                    logger.info(f"Using probability threshold: {probability_threshold}")
            else:
                # Take argmax to get final class predictions
                mask[valid_pixels] = np.argmax(
                    normalized_probs[:, valid_pixels], axis=0
                ).astype(np.uint8)

            # Check class distribution in predictions (summary only)
            unique_classes, class_counts = np.unique(
                mask[valid_pixels], return_counts=True
            )
            bg_ratio = np.sum(mask == 0) / mask.size
            if not quiet:
                logger.info(
                    f"Predicted classes: {len(unique_classes)} classes, Background: {bg_ratio:.1%}"
                )

        inference_time = time.time() - start_time
        if not quiet:
            logger.info(f"Inference completed in {inference_time:.2f} seconds")

        # Save output
        out_dir = os.path.abspath(os.path.dirname(output_path))
        os.makedirs(out_dir, exist_ok=True)
        _clear_predicted_nodata(out_meta, mask)
        with rasterio.open(output_path, "w", **out_meta) as dst:
            dst.write(mask, 1)

        if not quiet:
            logger.info(f"Saved prediction to {output_path}")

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
                    # Normalize probabilities
                    prob_band = np.zeros((height, width), dtype=np.float32)
                    prob_band[valid_pixels] = (
                        prob_accumulator[class_idx, valid_pixels]
                        / count_accumulator[valid_pixels]
                    )
                    dst.write(prob_band, class_idx + 1)

            if not quiet:
                logger.info(f"Saved probability map to {probability_path}")

            # Save individual class probabilities if requested
            if save_class_probabilities:
                # Prepare single-band metadata
                single_band_meta = meta.copy()
                single_band_meta.update({"count": 1, "dtype": "float32"})

                # Get base filename and extension
                prob_base = os.path.splitext(probability_path)[0]
                prob_ext = os.path.splitext(probability_path)[1]

                for class_idx in range(num_classes):
                    # Create filename for this class
                    class_prob_path = f"{prob_base}_class_{class_idx}{prob_ext}"

                    # Normalize probabilities
                    prob_band = np.zeros((height, width), dtype=np.float32)
                    prob_band[valid_pixels] = (
                        prob_accumulator[class_idx, valid_pixels]
                        / count_accumulator[valid_pixels]
                    )

                    # Save single-band file
                    with rasterio.open(class_prob_path, "w", **single_band_meta) as dst:
                        dst.write(prob_band, 1)

                    if not quiet:
                        logger.info(
                            f"Saved class {class_idx} probability to {class_prob_path}"
                        )

        return output_path, inference_time


def semantic_inference_on_image(
    model: torch.nn.Module,
    image_path: str,
    output_path: str,
    window_size: int = 512,
    overlap: int = 256,
    batch_size: int = 4,
    num_channels: int = 3,
    num_classes: int = 2,
    device: Optional[torch.device] = None,
    binary_output: bool = True,
    probability_path: Optional[str] = None,
    probability_threshold: Optional[float] = None,
    save_class_probabilities: bool = False,
    quiet: bool = False,
    channel_means: Optional[Sequence[float]] = None,
    channel_stds: Optional[Sequence[float]] = None,
    channel_mins: Optional[Sequence[float]] = None,
    channel_maxs: Optional[Sequence[float]] = None,
    **kwargs: Any,
) -> Tuple[str, float]:
    """
    Perform semantic segmentation inference on a regular image (JPG, PNG, etc.) using a sliding window approach.

    Args:
        model (torch.nn.Module): Trained semantic segmentation model.
        image_path (str): Path to input image file (JPG, PNG, etc.).
        output_path (str): Path to save output mask image.
        window_size (int): Size of sliding window for inference.
        overlap (int): Overlap between adjacent windows.
        batch_size (int): Batch size for inference.
        num_channels (int): Number of channels to use from the input image.
        num_classes (int): Number of classes in the model output.
        device (torch.device, optional): Device to run inference on.
        binary_output (bool): If True, convert multi-class output to binary (class > 0).
        probability_path (str, optional): Path to save probability map. If provided,
            the normalized class probabilities will be saved as a multi-band raster.
        probability_threshold (float, optional): Probability threshold for binary classification.
            Only used when num_classes=2. If provided, pixels with class 1 probability >= threshold
            are classified as class 1, otherwise class 0. If None (default), uses argmax.
        save_class_probabilities (bool): If True and probability_path is provided, saves each
            class probability as a separate single-band file. Defaults to False.
        quiet (bool): If True, suppress progress bar. Defaults to False.
        **kwargs: Additional arguments.

    Returns:
        tuple: Tuple containing output path and inference time in seconds.
    """
    from PIL import Image

    if device is None:
        device = get_device()

    norm_config = _validate_channel_normalization(
        num_channels=num_channels,
        channel_means=channel_means,
        channel_stds=channel_stds,
        channel_mins=channel_mins,
        channel_maxs=channel_maxs,
    )

    # Put model in evaluation mode
    model.to(device)
    model.eval()

    # Open the image using PIL
    with Image.open(image_path) as pil_img:
        # Convert to RGB if needed
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        # Convert to numpy array [H, W, C]
        img_array = np.array(pil_img, dtype=np.uint8)
        height, width = img_array.shape[:2]

        # Convert to [C, H, W] format like rasterio
        img_array = np.transpose(img_array, (2, 0, 1))

        if not quiet:
            logger.info(f"Processing image: {width}x{height}")

        # Initialize accumulator arrays for multi-class probability blending
        prob_accumulator = np.zeros((num_classes, height, width), dtype=np.float32)
        count_accumulator = np.zeros((height, width), dtype=np.float32)

        # Window origins that cover every pixel without repeating a window; an image
        # smaller than the window gets one padded window at the origin.
        y_starts = _sliding_window_starts(height, window_size, overlap)
        x_starts = _sliding_window_starts(width, window_size, overlap)

        total_windows = len(y_starts) * len(x_starts)
        if not quiet:
            logger.info(f"Processing {total_windows} windows...")

        if not quiet:
            pbar = tqdm(total=total_windows)
        else:
            pbar = None

        batch_inputs = []
        batch_positions = []
        batch_count = 0

        start_time = time.time()

        last_i, last_j = len(y_starts) - 1, len(x_starts) - 1
        for i, y in enumerate(y_starts):
            for j, x in enumerate(x_starts):

                # Extract window from image array
                y_end = min(y + window_size, height)
                x_end = min(x + window_size, width)
                window = img_array[:, y:y_end, x:x_end]

                if window.shape[1] == 0 or window.shape[2] == 0:
                    continue

                # Normalize real pixels first so zero-padded edge pixels remain 0.0
                image = _normalize_image_array(window, num_channels, norm_config)
                image, current_height, current_width = _pad_window(image, window_size)

                # Convert to tensor
                image_tensor = torch.tensor(image, device=device)

                # Add to batch
                batch_inputs.append(image_tensor)
                batch_positions.append((y, x, current_height, current_width))
                batch_count += 1

                # Process batch
                if batch_count == batch_size or (i == last_i and j == last_j):
                    with torch.no_grad():
                        batch_tensor = torch.stack(batch_inputs)
                        outputs = model(batch_tensor)

                        # Apply softmax to get class probabilities
                        probs = torch.softmax(outputs, dim=1)

                    # Process each output in the batch
                    for idx, prob in enumerate(probs):
                        y_pos, x_pos, h, w = batch_positions[idx]

                        # Create weight matrix for blending, preserving full weight
                        # on outer raster boundaries
                        weight = _compute_window_weight(
                            h, w, y_pos, x_pos, height, width, overlap
                        )

                        # Convert probabilities to numpy [C, H, W] - crop to actual size
                        prob_np = prob.cpu().numpy()[:, :h, :w]

                        # Accumulate weighted probabilities for each class
                        y_slice = slice(y_pos, y_pos + h)
                        x_slice = slice(x_pos, x_pos + w)

                        # Add weighted probabilities for each class
                        for class_idx in range(num_classes):
                            prob_accumulator[class_idx, y_slice, x_slice] += (
                                prob_np[class_idx] * weight
                            )

                        # Update weight accumulator
                        count_accumulator[y_slice, x_slice] += weight

                    # Reset batch
                    batch_inputs = []
                    batch_positions = []
                    batch_count = 0
                    if pbar is not None:
                        pbar.update(len(probs))

        if pbar is not None:
            pbar.close()

        # Calculate final mask by taking argmax of accumulated probabilities
        mask = np.zeros((height, width), dtype=np.uint8)
        valid_pixels = count_accumulator > 0

        if np.any(valid_pixels):
            # Normalize accumulated probabilities by weights
            normalized_probs = np.zeros_like(prob_accumulator)
            for class_idx in range(num_classes):
                normalized_probs[class_idx, valid_pixels] = (
                    prob_accumulator[class_idx, valid_pixels]
                    / count_accumulator[valid_pixels]
                )

            # Apply threshold for binary classification or use argmax
            if probability_threshold is not None and num_classes == 2:
                # Use threshold: classify as class 1 if probability >= threshold
                mask[valid_pixels] = (
                    normalized_probs[1, valid_pixels] >= probability_threshold
                ).astype(np.uint8)
                if not quiet:
                    logger.info(f"Using probability threshold: {probability_threshold}")
            else:
                # Take argmax to get final class predictions
                mask[valid_pixels] = np.argmax(
                    normalized_probs[:, valid_pixels], axis=0
                ).astype(np.uint8)

            # Check class distribution in predictions before binary conversion
            unique_classes, class_counts = np.unique(mask, return_counts=True)
            # Convert numpy types to regular Python types for cleaner output
            class_distribution = {
                int(cls): int(count) for cls, count in zip(unique_classes, class_counts)
            }
            if not quiet:
                logger.info(f"Raw predicted classes and counts: {class_distribution}")

            # Convert to binary if requested and num_classes == 2
            if binary_output and num_classes == 2:
                # For binary segmentation, convert class 1 to 255 (white) and class 0 to 0 (black)
                # Use proper thresholding to ensure only 0 and 255 values
                binary_mask = np.zeros_like(mask)
                binary_mask[mask > 0] = 255
                mask = binary_mask

                # Final check
                unique_classes, class_counts = np.unique(mask, return_counts=True)
                # Convert numpy types to regular Python types for cleaner output
                binary_distribution = {
                    int(cls): int(count)
                    for cls, count in zip(unique_classes, class_counts)
                }
                if not quiet:
                    logger.info(
                        f"Binary predicted classes and counts: {binary_distribution}"
                    )

        inference_time = time.time() - start_time
        if not quiet:
            logger.info(f"Inference completed in {inference_time:.2f} seconds")

        # Save output as image
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        # For binary masks, use PNG to avoid JPEG compression artifacts
        if binary_output and num_classes == 2:
            # Change extension to PNG if binary output to preserve exact values
            output_path_png = os.path.splitext(output_path)[0] + ".png"
            output_img = Image.fromarray(mask, mode="L")
            output_img.save(output_path_png)
            if not quiet:
                logger.info(
                    f"Saved binary prediction to {output_path_png} (PNG format to preserve exact values)"
                )

            # Also save the original requested format for compatibility
            if output_path != output_path_png:
                output_img.save(output_path)
                logger.info(
                    f"Also saved to {output_path} (may have compression artifacts)"
                )
        else:
            output_img = Image.fromarray(mask, mode="L")
            output_img.save(output_path)
            if not quiet:
                logger.info(f"Saved prediction to {output_path}")

        # Save probability map if requested
        if probability_path is not None:
            prob_dir = os.path.abspath(os.path.dirname(probability_path))
            os.makedirs(prob_dir, exist_ok=True)

            # For regular images, we'll save as a multi-channel TIFF
            # since we need to preserve floating point values
            import rasterio
            from rasterio.transform import from_bounds

            # Create a simple affine transform (identity transform for pixel coordinates)
            transform = from_bounds(0, 0, width, height, width, height)

            # Prepare probability output metadata
            prob_meta = {
                "driver": "GTiff",
                "height": height,
                "width": width,
                "count": num_classes,
                "dtype": "float32",
                "transform": transform,
            }

            # Save normalized probabilities as multi-band raster
            with rasterio.open(probability_path, "w", **prob_meta) as dst:
                for class_idx in range(num_classes):
                    # Normalize probabilities
                    prob_band = np.zeros((height, width), dtype=np.float32)
                    prob_band[valid_pixels] = normalized_probs[class_idx, valid_pixels]
                    dst.write(prob_band, class_idx + 1)

            if not quiet:
                logger.info(f"Saved probability map to {probability_path}")

            # Save individual class probabilities if requested
            if save_class_probabilities:
                # Prepare single-band metadata
                single_band_meta = {
                    "driver": "GTiff",
                    "height": height,
                    "width": width,
                    "count": 1,
                    "dtype": "float32",
                    "transform": transform,
                }

                # Get base filename and extension
                prob_base = os.path.splitext(probability_path)[0]
                prob_ext = os.path.splitext(probability_path)[1]

                for class_idx in range(num_classes):
                    # Create filename for this class
                    class_prob_path = f"{prob_base}_class_{class_idx}{prob_ext}"

                    # Normalize probabilities
                    prob_band = np.zeros((height, width), dtype=np.float32)
                    prob_band[valid_pixels] = normalized_probs[class_idx, valid_pixels]

                    # Save single-band file
                    with rasterio.open(class_prob_path, "w", **single_band_meta) as dst:
                        dst.write(prob_band, 1)

                    if not quiet:
                        logger.info(
                            f"Saved class {class_idx} probability to {class_prob_path}"
                        )

        return output_path, inference_time


class _ProbabilityEnsemble(torch.nn.Module):
    """Average class probabilities while preserving the logits-style interface."""

    def __init__(self, models: List[torch.nn.Module]) -> None:
        """Register compatible members and reject an empty ensemble."""
        super().__init__()
        if not models:
            raise ValueError("An ensemble must contain at least one model.")
        self.models = torch.nn.ModuleList(models)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return log mean probabilities for the existing softmax inference API."""
        total = None
        for model in self.models:
            probabilities = model(images).float().softmax(dim=1)
            if total is not None and probabilities.shape != total.shape:
                raise ValueError("Ensemble models must produce the same output shape.")
            total = probabilities if total is None else total + probabilities
        mean = total / len(self.models)
        # Existing window inference applies softmax, recovering the mean exactly
        # up to floating-point precision, rather than averaging model logits.
        return mean.clamp_min(torch.finfo(mean.dtype).tiny).log()


def _load_segmentation_model(
    model_path: Union[str, List[str]],
    architecture: str,
    encoder_name: str,
    num_channels: int,
    num_classes: int,
    device: torch.device,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> torch.nn.Module:
    """Load one checkpoint or a probability ensemble of compatible checkpoints."""
    paths = list(model_path) if isinstance(model_path, (list, tuple)) else [model_path]
    if not paths:
        raise ValueError("model_path must contain at least one checkpoint.")
    resolved = []
    for path in paths:
        path = os.fspath(path)
        if not os.path.isfile(path):
            try:
                path = download_model_from_hf(path)
            except Exception as exc:
                raise FileNotFoundError(f"Model file not found: {path}") from exc
        resolved.append(os.path.abspath(path))
    if len({os.path.normcase(path) for path in resolved}) != len(resolved):
        raise ValueError("model_path contains duplicate checkpoints.")

    models = []
    for path in resolved:
        model = get_smp_model(
            architecture=architecture,
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=num_channels,
            classes=num_classes,
            **(model_kwargs or {}),
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model_state_dict", state)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state)
        models.append(model)
    model = models[0] if len(models) == 1 else _ProbabilityEnsemble(models)
    model.to(device)
    model.eval()
    if len(models) > 1:
        logger.info("Loaded probability ensemble of %s models", len(models))
    return model


def semantic_segmentation(
    input_path: str,
    output_path: str,
    model_path: Union[str, List[str]],
    architecture: str = "unet",
    encoder_name: str = "resnet34",
    num_channels: int = 3,
    num_classes: int = 2,
    window_size: int = 512,
    overlap: int = 256,
    batch_size: int = 4,
    device: Optional[torch.device] = None,
    probability_path: Optional[str] = None,
    probability_threshold: Optional[float] = None,
    save_class_probabilities: bool = False,
    quiet: bool = False,
    channel_means: Optional[Sequence[float]] = None,
    channel_stds: Optional[Sequence[float]] = None,
    channel_mins: Optional[Sequence[float]] = None,
    channel_maxs: Optional[Sequence[float]] = None,
    **kwargs: Any,
) -> None:
    """
    Perform semantic segmentation on an image file using a trained model.

    This function automatically detects the input format and uses the appropriate
    inference method for either GeoTIFF files or regular image formats (JPG, PNG, etc.).

    The nodata value of the input is kept in a GeoTIFF output mask
    unless it is also a predicted value, which would hide those pixels.

    Args:
        input_path (str): Path to input image file (GeoTIFF, JPG, PNG, etc.).
        output_path (str): Path to save output mask file.
        model_path (str or list of str): Checkpoint path, or a list of compatible
            checkpoints to ensemble with equal-weight mean class probabilities.
            For k-fold deployment, pass summary['ensemble_model_paths'] after all
            folds complete. All models must share architecture and preprocessing.
        architecture (str): Model architecture used for training.
        encoder_name (str): Encoder backbone name used for training.
        num_channels (int): Number of channels in the input image and model.
        num_classes (int): Number of classes in the model.
        window_size (int): Size of sliding window for inference.
        overlap (int): Overlap between adjacent windows.
        batch_size (int): Batch size for inference.
        device (torch.device, optional): Device to run inference on.
        probability_path (str, optional): Path to save probability map. If provided,
            the normalized class probabilities will be saved as a multi-band raster
            where each band contains probabilities for each class.
        probability_threshold (float, optional): Probability threshold for binary classification.
            Only used when num_classes=2. If provided, pixels with class 1 probability >= threshold
            are classified as class 1, otherwise class 0. If None (default), uses argmax.
            Must be between 0 and 1.
        save_class_probabilities (bool): If True and probability_path is provided, saves each
            class probability as a separate single-band file. Files will be named like
            "probability_class_0.tif", "probability_class_1.tif", etc. in the same directory
            as probability_path. Defaults to False.
        quiet (bool): If True, suppress progress bar. Defaults to False.
        channel_means (Sequence[float], optional): Per-channel mean for z-score
            normalization. If all four normalization arguments are None, automatically
            loads ``normalization.json`` next to ``model_path`` when present, otherwise
            falls back to legacy ``/ 255.0``.
        channel_stds (Sequence[float], optional): Per-channel std for z-score normalization.
        channel_mins (Sequence[float], optional): Per-channel lower bound for min-max scaling.
        channel_maxs (Sequence[float], optional): Per-channel upper bound for min-max scaling.
        **kwargs: Additional arguments.

    Returns:
        None: Output mask is saved to output_path.
    """
    if device is None:
        device = get_device()

    norm_config = _resolve_inference_normalization(
        model_path=model_path,
        num_channels=num_channels,
        channel_means=channel_means,
        channel_stds=channel_stds,
        channel_mins=channel_mins,
        channel_maxs=channel_maxs,
    )
    resolved_norm_kwargs: Dict[str, Any] = {}
    if norm_config is not None:
        if norm_config["mode"] == "zscore":
            resolved_norm_kwargs["channel_means"] = norm_config["means"]
            resolved_norm_kwargs["channel_stds"] = norm_config["stds"]
        elif norm_config["mode"] == "minmax":
            resolved_norm_kwargs["channel_mins"] = norm_config["mins"]
            resolved_norm_kwargs["channel_maxs"] = norm_config["maxs"]

    # Detect file format based on extension
    input_ext = os.path.splitext(input_path)[1].lower()
    is_geotiff = input_ext in [".tif", ".tiff", ".jp2", ".img"]
    formats = {
        ".tif": "GeoTIFF",
        ".tiff": "GeoTIFF",
        ".jp2": "JP2OpenJPEG",
        ".img": "IMG",
    }

    if not quiet:
        logger.info(
            f"Input file format: {formats[input_ext] if is_geotiff else 'Regular image'} ({input_ext})"
        )

    model = _load_segmentation_model(
        model_path, architecture, encoder_name, num_channels, num_classes, device
    )

    # Validate probability_threshold
    if probability_threshold is not None:
        if not (0 <= probability_threshold <= 1):
            raise ValueError("probability_threshold must be between 0 and 1")
        if num_classes != 2:
            raise ValueError(
                "probability_threshold is only supported for binary classification (num_classes=2)"
            )

    # Use appropriate inference function based on file format
    if is_geotiff:
        semantic_inference_on_geotiff(
            model=model,
            geotiff_path=input_path,
            output_path=output_path,
            window_size=window_size,
            overlap=overlap,
            batch_size=batch_size,
            num_channels=num_channels,
            num_classes=num_classes,
            device=device,
            probability_path=probability_path,
            probability_threshold=probability_threshold,
            save_class_probabilities=save_class_probabilities,
            quiet=quiet,
            **resolved_norm_kwargs,
            **kwargs,
        )
    else:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.abspath(os.path.dirname(output_path)), exist_ok=True)

        semantic_inference_on_image(
            model=model,
            image_path=input_path,
            output_path=output_path,
            window_size=window_size,
            overlap=overlap,
            batch_size=batch_size,
            num_channels=num_channels,
            num_classes=num_classes,
            device=device,
            binary_output=True,  # Convert to binary output for better visualization
            probability_path=probability_path,
            probability_threshold=probability_threshold,
            save_class_probabilities=save_class_probabilities,
            quiet=quiet,
            **resolved_norm_kwargs,
            **kwargs,
        )


def semantic_segmentation_batch(
    input_dir: str,
    output_dir: str,
    model_path: Union[str, List[str]],
    architecture: str = "unet",
    encoder_name: str = "resnet34",
    num_channels: int = 3,
    num_classes: int = 2,
    window_size: int = 512,
    overlap: int = 256,
    batch_size: int = 4,
    device: Optional[torch.device] = None,
    filenames: Optional[List[str]] = None,
    quiet: bool = False,
    input_files: Optional[List[str]] = None,
    skip_existing: bool = False,
    model_kwargs: Optional[Dict[str, Any]] = None,
    raise_on_error: bool = False,
    channel_means: Optional[Sequence[float]] = None,
    channel_stds: Optional[Sequence[float]] = None,
    channel_mins: Optional[Sequence[float]] = None,
    channel_maxs: Optional[Sequence[float]] = None,
    **kwargs: Any,
) -> None:
    """
    Perform semantic segmentation on a batch of images from an input directory.

    This function processes all images in a directory and saves the results to an output directory.
    It automatically detects the input format and uses the appropriate inference method for either
    GeoTIFF files or regular image formats (JPG, PNG, etc.). For GeoTIFF inputs, outputs are saved
    as GeoTIFF. For other formats, outputs are saved as PNG to preserve exact values.

    Args:
        input_dir (str): Directory containing input image files to process.
        output_dir (str): Directory to save output mask files.
        model_path (str or list of str): Checkpoint path, or compatible checkpoint
            paths to ensemble by averaging class probabilities before thresholding
            or argmax. Pass summary['ensemble_model_paths'] for k-fold deployment.
            Ensemble predictions on training tiles are not OOF evaluation.
        architecture (str): Model architecture used for training. Defaults to "unet".
        encoder_name (str): Encoder backbone name used for training. Defaults to "resnet34".
        num_channels (int): Number of channels in the input image and model. Defaults to 3.
        num_classes (int): Number of classes in the model. Defaults to 2.
        window_size (int): Size of sliding window for inference. Defaults to 512.
        overlap (int): Overlap between adjacent windows. Defaults to 256.
        batch_size (int): Batch size for inference. Defaults to 4.
        device (torch.device, optional): Device to run inference on. If None, uses CUDA if available.
        filenames (list, optional): List of output filenames. If None, defaults to
            "<input_filename>_mask.<ext>" for each input file where <ext> is "tif" for GeoTIFF
            inputs and "png" for other formats. If provided, must match the number of input files.
        quiet (bool): If True, suppress progress bar. Defaults to False.
        input_files (list, optional): Explicit input paths (absolute or relative
            to input_dir) to process, in the supplied order. Use a fold's held-out
            files to avoid predicting its training images. Defaults to all
            supported files in input_dir.
        skip_existing (bool): Skip output files that already exist. Use only when
            those outputs were generated with the intended model/settings.
        model_kwargs (dict, optional): Additional architecture arguments matching
            those supplied to train_segmentation_model, such as encoder_depth.
        raise_on_error (bool): Raise immediately when an image fails inference.
            Built-in CV enables this to prevent incomplete or stale OOF scores.
            Defaults to False, preserving batch processing's log-and-continue behavior.
        **kwargs: Additional arguments passed to the inference functions.

    Returns:
        None: Output masks are saved to output_dir.

    Raises:
        FileNotFoundError: If input_dir doesn't exist or contains no supported image files.
        ValueError: If filenames is provided but doesn't match the number of input files.
    """
    if device is None:
        device = get_device()

    # Check if input directory exists
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    # Create output directory if it doesn't exist
    os.makedirs(os.path.abspath(output_dir), exist_ok=True)

    # Get all supported image files
    image_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    if input_files is None:
        image_files = sorted(
            os.path.join(input_dir, f)
            for f in os.listdir(input_dir)
            if f.lower().endswith(image_extensions)
        )
    else:
        image_files = [
            os.path.abspath(
                os.fspath(path)
                if os.path.isabs(path)
                else os.path.join(input_dir, path)
            )
            for path in input_files
        ]
        if len({os.path.normcase(path) for path in image_files}) != len(image_files):
            raise ValueError("input_files contains duplicate paths.")
        for path in image_files:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Input image not found: {path}")
            if not path.lower().endswith(image_extensions):
                raise ValueError(f"Unsupported input image: {path}")

    if len(image_files) == 0:
        raise FileNotFoundError(f"No supported image files found in {input_dir}")

    logger.info(f"Found {len(image_files)} image files to process")

    # Load each model once; window inference averages probabilities per batch.
    model = _load_segmentation_model(
        model_path,
        architecture,
        encoder_name,
        num_channels,
        num_classes,
        device,
        model_kwargs=model_kwargs,
    )

    norm_config = _resolve_inference_normalization(
        model_path=model_path,
        num_channels=num_channels,
        channel_means=channel_means,
        channel_stds=channel_stds,
        channel_mins=channel_mins,
        channel_maxs=channel_maxs,
    )
    resolved_norm_kwargs: Dict[str, Any] = {}
    if norm_config is not None:
        if norm_config["mode"] == "zscore":
            resolved_norm_kwargs["channel_means"] = norm_config["means"]
            resolved_norm_kwargs["channel_stds"] = norm_config["stds"]
        elif norm_config["mode"] == "minmax":
            resolved_norm_kwargs["channel_mins"] = norm_config["mins"]
            resolved_norm_kwargs["channel_maxs"] = norm_config["maxs"]

    # Generate output filenames if not provided
    if filenames is None:
        filenames = []
        for image_file in image_files:
            base_name = os.path.splitext(os.path.basename(image_file))[0]
            input_ext = os.path.splitext(image_file)[1].lower()

            # Use GeoTIFF extension for GeoTIFF inputs, PNG for others
            if input_ext in [".tif", ".tiff"]:
                output_ext = ".tif"
            else:
                output_ext = ".png"

            output_filename = f"{base_name}_mask{output_ext}"
            filenames.append(os.path.join(output_dir, output_filename))
    else:
        # Validate filenames list
        if len(filenames) != len(image_files):
            raise ValueError(
                f"Number of filenames ({len(filenames)}) must match number of input files ({len(image_files)})"
            )

    # Process each image
    if len({os.path.normcase(os.path.abspath(p)) for p in filenames}) != len(filenames):
        raise ValueError("Output filenames must be unique.")
    for i, (input_path, output_path) in enumerate(zip(image_files, filenames)):
        if skip_existing and os.path.isfile(output_path):
            continue
        logger.info(
            f"Processing file {i + 1}/{len(image_files)}: {os.path.basename(input_path)}"
        )

        # Detect file format based on extension
        input_ext = os.path.splitext(input_path)[1].lower()
        is_geotiff = input_ext in [".tif", ".tiff"]

        try:
            # Use appropriate inference function based on file format
            if is_geotiff:
                semantic_inference_on_geotiff(
                    model=model,
                    geotiff_path=input_path,
                    output_path=output_path,
                    window_size=window_size,
                    overlap=overlap,
                    batch_size=batch_size,
                    num_channels=num_channels,
                    num_classes=num_classes,
                    device=device,
                    quiet=quiet,
                    **resolved_norm_kwargs,
                    **kwargs,
                )
            else:
                semantic_inference_on_image(
                    model=model,
                    image_path=input_path,
                    output_path=output_path,
                    window_size=window_size,
                    overlap=overlap,
                    batch_size=batch_size,
                    num_channels=num_channels,
                    num_classes=num_classes,
                    device=device,
                    binary_output=num_classes == 2,
                    quiet=quiet,
                    **resolved_norm_kwargs,
                    **kwargs,
                )
        except Exception as e:
            if raise_on_error:
                raise
            logger.error(f"Error processing {input_path}: {str(e)}")
            continue

    logger.info(f"Batch processing completed. Results saved to {output_dir}")


def train_instance_segmentation_model(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    input_format: str = "directory",
    num_classes: int = 2,
    num_channels: int = 3,
    batch_size: int = 4,
    num_epochs: int = 10,
    learning_rate: float = 0.005,
    seed: int = 42,
    val_split: float = 0.2,
    visualize: bool = False,
    device: Optional[torch.device] = None,
    num_workers: Optional[int] = None,
    verbose: bool = True,
    instance_labels: bool = False,
    multiclass: bool = False,
    early_stopping_patience: Optional[int] = None,
    early_stopping_min_delta: float = 0.0,
    **kwargs: Any,
) -> torch.nn.Module:
    """
    Train an instance segmentation model using Mask R-CNN.

    This is a wrapper function for train_MaskRCNN_model with clearer naming.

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
        num_classes (int): Number of classes (including background). Defaults to 2.
        num_channels (int): Number of input channels. Defaults to 3.
        batch_size (int): Batch size for training. Defaults to 4.
        num_epochs (int): Number of training epochs. Defaults to 10.
        learning_rate (float): Initial learning rate. Defaults to 0.005.
        seed (int): Random seed for reproducibility. Defaults to 42.
        val_split (float): Fraction of data to use for validation (0-1). Defaults to 0.2.
        visualize (bool): Whether to generate visualizations. Defaults to False.
        device (torch.device): Device to train on. If None, uses CUDA if available.
        num_workers (int): Number of workers for data loading. If None, uses 0.
            GeoTIFF loading through rasterio/GDAL can hang when forked by
            DataLoader workers, especially in notebooks. Pass a positive value
            explicitly when multiprocessing is known to be stable.
        verbose (bool): If True, prints detailed training progress. Defaults to True.
        instance_labels (bool): If True, treat label mask pixel values as
            pre-assigned instance IDs instead of running connected-component
            labeling. Use this when label masks already encode unique integers
            per object (e.g., Fields of The World dataset). Defaults to False.
        multiclass (bool): If True (and ``input_format='directory'``), read
            per-instance class IDs from the label mask pixel values using
            per-class connected-component labeling. Recommended for
            multi-class training with ``num_classes > 2`` when using the
            directory input format. If left False with ``num_classes > 2``
            in directory mode, every target is silently assigned label ``1``
            and the model will only learn the first foreground class; a
            warning is emitted in that case. Defaults to False.
        early_stopping_patience (int, optional): Number of epochs to wait for
            improvement before stopping training. Defaults to None.
        early_stopping_min_delta (float): Minimum change in the monitored metric
            (IoU) to qualify as an improvement. Defaults to 0.0.
        **kwargs: Additional arguments passed to train_MaskRCNN_model.

    Returns:
        None: Model weights are saved to output_dir.
    """
    # Create model with the specified number of classes
    model = get_instance_segmentation_model(
        num_classes=num_classes, num_channels=num_channels, pretrained=True
    )

    return train_MaskRCNN_model(
        images_dir=images_dir,
        labels_dir=labels_dir,
        output_dir=output_dir,
        input_format=input_format,
        num_channels=num_channels,
        num_classes=num_classes,
        model=model,
        batch_size=batch_size,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        seed=seed,
        val_split=val_split,
        visualize=visualize,
        device=device,
        num_workers=num_workers,
        verbose=verbose,
        instance_labels=instance_labels,
        multiclass=multiclass,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        **kwargs,
    )


def instance_segmentation(
    input_path: str,
    output_path: str,
    model_path: str,
    window_size: int = 512,
    overlap: int = 256,
    confidence_threshold: float = 0.5,
    nms_threshold: float = 0.3,
    batch_size: int = 4,
    num_channels: int = 3,
    num_classes: int = 2,
    class_names: Optional[List[str]] = None,
    vectorize: bool = False,
    vector_path: Optional[str] = None,
    use_mask_geometry: bool = True,
    simplify_tolerance: float = 0.0,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Perform instance segmentation on a GeoTIFF using a pre-trained Mask
    R-CNN model.

    Saves three raster files (instance IDs, class labels, confidence scores)
    and optionally a vector file with polygon geometries and attributes.

    The nodata value of the input is kept in the instance and class rasters
    unless it is also a predicted value, which would hide those pixels.

    Args:
        input_path (str): Path to input GeoTIFF file.
        output_path (str): Path to save the instance ID raster. Class and
            score rasters are saved alongside with ``_class`` and ``_score``
            suffixes.
        model_path (str): Path to trained model weights.
        window_size (int): Size of sliding window for inference. Defaults
            to 512.
        overlap (int): Overlap between adjacent windows. Defaults to 256.
        confidence_threshold (float): Confidence threshold for predictions
            (0-1). Defaults to 0.5.
        nms_threshold (float): IoU threshold for non-maximum suppression.
            Defaults to 0.3.
        batch_size (int): Batch size for inference. Defaults to 4.
        num_channels (int): Number of channels in the input image and model.
            Defaults to 3.
        num_classes (int): Number of classes (including background).
            Defaults to 2.
        class_names (list, optional): List of class names where index 0 is
            the background class. Used for the vector output class_name
            attribute.
        vectorize (bool): If True, convert detections to a vector file with
            polygon geometries and attributes (geometry, class_id,
            class_name, score, instance_id, area_pixels). Defaults to False.
        vector_path (str, optional): Path to save the vector output. If None
            and vectorize is True, derives the path from output_path with a
            ``.gpkg`` extension.
        use_mask_geometry (bool): If True, use the instance mask polygons as
            geometry. If False, use bounding box rectangles. Only used when
            vectorize is True. Defaults to True.
        simplify_tolerance (float): Tolerance for polygon simplification in
            georeferenced units. Only used when vectorize is True and
            use_mask_geometry is True. Defaults to 0.0.
        device (torch.device): Device to run inference on. If None, uses
            CUDA if available.
        **kwargs: Additional arguments passed to
            instance_segmentation_inference_on_geotiff.

    Returns:
        dict: Dictionary with keys:
            - instance (str): Path to the instance ID raster.
            - class_label (str): Path to the class label raster.
            - score (str): Path to the confidence score raster.
            - vector (str or None): Path to the vector file, if vectorize
              is True.
            - inference_time (float): Inference time in seconds.
            - detections (list): List of detection dicts with keys: mask
              (window-sized np.ndarray), mask_offset (tuple of y, x, h, w),
              score, box, label, instance_id.
    """
    from .object_detect import detections_to_geodataframe

    # Create model with the specified number of classes
    model = get_instance_segmentation_model(
        num_classes=num_classes, num_channels=num_channels, pretrained=True
    )

    # Load the trained model
    if device is None:
        device = get_device()

    # Load state dict and handle DataParallel module prefix
    state_dict = _safe_torch_load(model_path, map_location=device)

    # Remove 'module.' prefix if present (from DataParallel training)
    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            key.replace("module.", ""): value for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(device)

    # Run inference
    output_paths, inference_time, detections = (
        instance_segmentation_inference_on_geotiff(
            model=model,
            geotiff_path=input_path,
            output_path=output_path,
            window_size=window_size,
            overlap=overlap,
            confidence_threshold=confidence_threshold,
            nms_threshold=nms_threshold,
            batch_size=batch_size,
            num_channels=num_channels,
            device=device,
            **kwargs,
        )
    )

    result = {
        "instance": output_paths["instance"],
        "class_label": output_paths["class_label"],
        "score": output_paths["score"],
        "vector": None,
        "inference_time": inference_time,
        "detections": detections,
    }

    # Optionally create vector output
    if vectorize and len(detections) > 0:
        if vector_path is None:
            base, _ = os.path.splitext(output_path)
            vector_path = f"{base}.gpkg"

        gdf = detections_to_geodataframe(
            detections=detections,
            geotiff_path=input_path,
            class_names=class_names,
            use_mask_geometry=use_mask_geometry,
            simplify_tolerance=simplify_tolerance,
        )
        gdf.to_file(vector_path, driver="GPKG")
        result["vector"] = vector_path
        logger.info(f"Saved vector output to {vector_path}")

    return result


def instance_segmentation_batch(
    input_dir: str,
    output_dir: str,
    model_path: str,
    window_size: int = 512,
    overlap: int = 256,
    confidence_threshold: float = 0.5,
    nms_threshold: float = 0.3,
    batch_size: int = 4,
    num_channels: int = 3,
    num_classes: int = 2,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> None:
    """
    Perform instance segmentation on multiple GeoTIFF files using a pre-trained
    Mask R-CNN model.

    Args:
        input_dir (str): Directory containing input GeoTIFF files.
        output_dir (str): Directory to save output mask GeoTIFF files.
        model_path (str): Path to trained model weights.
        window_size (int): Size of sliding window for inference. Defaults to 512.
        overlap (int): Overlap between adjacent windows. Defaults to 256.
        confidence_threshold (float): Confidence threshold for predictions
            (0-1). Defaults to 0.5.
        nms_threshold (float): IoU threshold for non-maximum suppression.
            Defaults to 0.3.
        batch_size (int): Batch size for inference. Defaults to 4.
        num_channels (int): Number of channels in the input image and model.
            Defaults to 3.
        num_classes (int): Number of classes (including background).
            Defaults to 2.
        device (torch.device): Device to run inference on. If None, uses
            CUDA if available.
        **kwargs: Additional arguments passed to
            instance_segmentation_inference_on_geotiff.

    Returns:
        None: Output masks are saved to output_dir.
    """
    # Create model with the specified number of classes
    model = get_instance_segmentation_model(
        num_classes=num_classes, num_channels=num_channels, pretrained=True
    )

    # Load the trained model
    if device is None:
        device = get_device()

    # Load state dict and handle DataParallel module prefix
    state_dict = _safe_torch_load(model_path, map_location=device)

    # Remove 'module.' prefix if present (from DataParallel training)
    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            key.replace("module.", ""): value for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(device)

    # Process all GeoTIFF files in the input directory
    import glob

    input_files = glob.glob(os.path.join(input_dir, "*.tif")) + glob.glob(
        os.path.join(input_dir, "*.tiff")
    )

    if not input_files:
        logger.info(f"No GeoTIFF files found in {input_dir}")
        return

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Processing {len(input_files)} files...")

    for input_file in input_files:
        try:
            # Generate output filename
            base_name = os.path.splitext(os.path.basename(input_file))[0]
            output_file = os.path.join(output_dir, f"{base_name}_instances.tif")

            logger.info(f"Processing {input_file}...")

            # Run instance segmentation inference
            instance_segmentation_inference_on_geotiff(
                model=model,
                geotiff_path=input_file,
                output_path=output_file,
                window_size=window_size,
                overlap=overlap,
                confidence_threshold=confidence_threshold,
                nms_threshold=nms_threshold,
                batch_size=batch_size,
                num_channels=num_channels,
                device=device,
                **kwargs,
            )

            logger.info(f"Saved result to {output_file}")

        except Exception as e:
            logger.error(f"Error processing {input_file}: {str(e)}")
            continue

    logger.info(f"Batch processing completed. Results saved to {output_dir}")


def lightly_train_model(
    data_dir: str,
    output_dir: str,
    model: str = "torchvision/resnet50",
    method: str = "simclr",
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-4,
    **kwargs: Any,
) -> str:
    """
    Train a model using Lightly Train for self-supervised pretraining.

    Args:
        data_dir (str): Directory containing unlabeled images for training.
        output_dir (str): Directory to save training outputs and model checkpoints.
        model (str): Model architecture to train. Supports models from torchvision,
            timm, ultralytics, etc. Default is "torchvision/resnet50".
        method (str): Self-supervised learning method. Options include:
            - "simclr": Works with CNN models (ResNet, EfficientNet, etc.)
            - "dino": Works with both CNNs and ViTs
            - "dinov2": Requires ViT models only
            - "dinov2_distillation": Requires ViT models only (recommended for ViTs)
            Default is "simclr" (compatible with the default ResNet-50 model).
        epochs (int): Number of training epochs. Default is 100.
        batch_size (int): Batch size for training. Default is 64.
        learning_rate (float): Learning rate for training, forwarded via
            ``optim_args["lr"]`` unless already set in ``optim_args``.
            Default is 1e-4.
        **kwargs: Additional arguments passed to lightly_train.train().

    Returns:
        str: Path to the exported model file.

    Raises:
        ImportError: If lightly-train is not installed.
        ValueError: If data_dir does not exist, is empty, or incompatible model/method.

    Note:
        Model/Method compatibility:
        - CNN models (ResNet, EfficientNet): Use "simclr" or "dino"
        - ViT models: Use "dinov2", "dinov2_distillation", or "dino"

    Example:
        >>> # For CNN models (ResNet, EfficientNet)
        >>> model_path = lightly_train_model(
        ...     data_dir="path/to/unlabeled/images",
        ...     output_dir="path/to/output",
        ...     model="torchvision/resnet50",
        ...     method="simclr",  # Use simclr for CNNs
        ...     epochs=50
        ... )
        >>> # For ViT models
        >>> model_path = lightly_train_model(
        ...     data_dir="path/to/unlabeled/images",
        ...     output_dir="path/to/output",
        ...     model="timm/vit_base_patch16_224",
        ...     method="dinov2",  # dinov2 requires ViT
        ...     epochs=50
        ... )
    """
    if not LIGHTLY_TRAIN_AVAILABLE:
        raise ImportError(
            "lightly-train is not installed. Please install it with: "
            "pip install lightly-train"
        )

    if not os.path.exists(data_dir):
        raise ValueError(f"Data directory does not exist: {data_dir}")

    # Check if data directory contains images
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(data_dir, "**", ext), recursive=True))

    if not image_files:
        raise ValueError(f"No image files found in {data_dir}")

    # Validate model/method compatibility
    is_vit_model = "vit" in model.lower() or "vision_transformer" in model.lower()

    if method in ["dinov2", "dinov2_distillation"] and not is_vit_model:
        raise ValueError(
            f"Method '{method}' requires a Vision Transformer (ViT) model, but got '{model}'.\n"
            f"Solutions:\n"
            f"  1. Use a ViT model: model='timm/vit_base_patch16_224'\n"
            f"  2. Use a CNN-compatible method: method='simclr' or method='dino'\n"
            f"\nFor CNN models (ResNet, EfficientNet), use 'simclr' or 'dino'.\n"
            f"For ViT models, use 'dinov2', 'dinov2_distillation', or 'dino'."
        )

    logger.info(f"Found {len(image_files)} images in {data_dir}")
    logger.info(f"Starting self-supervised pretraining with {method} method...")
    logger.info(f"Model: {model}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Detect if running in notebook environment and set appropriate configuration
    def is_notebook():
        try:
            from IPython import get_ipython

            if get_ipython() is not None:
                return True
        except (ImportError, NameError):
            pass
        return False

    # Force single-device training in notebooks to avoid DDP strategy issues
    if is_notebook():
        # Only override if not explicitly set by user
        if "accelerator" not in kwargs:
            # Use CPU in notebooks to avoid DDP incompatibility
            # Users can still override by passing accelerator='gpu'
            kwargs["accelerator"] = "cpu"
        if "devices" not in kwargs:
            kwargs["devices"] = 1  # Force single device

    if learning_rate is not None:
        optim_args = dict(kwargs.get("optim_args") or {})
        optim_args.setdefault("lr", learning_rate)
        kwargs["optim_args"] = optim_args

    # Train the model using Lightly Train
    lightly_train.train(
        out=output_dir,
        data=data_dir,
        model=model,
        method=method,
        epochs=epochs,
        batch_size=batch_size,
        **kwargs,
    )

    # Return path to the exported model
    exported_model_path = os.path.join(
        output_dir, "exported_models", "exported_last.pt"
    )

    if os.path.exists(exported_model_path):
        logger.info(
            f"Model training completed. Exported model saved to: {exported_model_path}"
        )
        return exported_model_path
    else:
        # Check for alternative export paths
        possible_paths = [
            os.path.join(output_dir, "exported_models", "exported_best.pt"),
            os.path.join(output_dir, "checkpoints", "last.ckpt"),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                logger.info(
                    f"Model training completed. Exported model saved to: {path}"
                )
                return path

        logger.info(f"Model training completed. Output saved to: {output_dir}")
        return output_dir


def load_lightly_pretrained_model(
    model_path: str,
    model_architecture: str = "torchvision/resnet50",
    device: str = None,
) -> torch.nn.Module:
    """
    Load a pretrained model from Lightly Train.

    Args:
        model_path (str): Path to the pretrained model file (.pt format).
        model_architecture (str): Architecture of the model to load.
            Default is "torchvision/resnet50".
        device (str): Device to load the model on. If None, uses CPU.

    Returns:
        torch.nn.Module: Loaded pretrained model ready for fine-tuning.

    Raises:
        FileNotFoundError: If model_path does not exist.
        ImportError: If required libraries are not available.

    Example:
        >>> model = load_lightly_pretrained_model(
        ...     model_path="path/to/pretrained_model.pt",
        ...     model_architecture="torchvision/resnet50",
        ...     device="cuda"
        ... )
        >>> # Fine-tune the model with your existing training pipeline
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info(f"Loading pretrained model from: {model_path}")

    # Load the model based on architecture
    if model_architecture.startswith("torchvision/"):
        model_name = model_architecture.replace("torchvision/", "")

        # Import the model from torchvision
        if hasattr(torchvision.models, model_name):
            model = getattr(torchvision.models, model_name)()
        else:
            raise ValueError(f"Unknown torchvision model: {model_name}")

    elif model_architecture.startswith("timm/"):
        try:
            import timm

            model_name = model_architecture.replace("timm/", "")
            model = timm.create_model(model_name)
        except ImportError:
            raise ImportError(
                "timm is required for TIMM models. Install with: pip install timm"
            )

    else:
        # For other architectures, try to import from torchvision as default
        try:
            model = getattr(torchvision.models, model_architecture)()
        except AttributeError:
            raise ValueError(f"Unsupported model architecture: {model_architecture}")

    # Load the pretrained weights
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        # For backward compatibility with older PyTorch versions
        state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)

    logger.info(f"Successfully loaded pretrained model: {model_architecture}")
    return model


def lightly_embed_images(
    data_dir: str,
    model_path: str,
    output_path: str,
    model_architecture: str = None,  # Deprecated, kept for backwards compatibility
    batch_size: int = 64,
    **kwargs: Any,
) -> str:
    """
    Generate embeddings for images using a Lightly Train pretrained model.

    Args:
        data_dir (str): Directory containing images to embed.
        model_path (str): Path to the pretrained model checkpoint file (.ckpt).
        output_path (str): Path to save the embeddings (as .pt file).
        model_architecture (str): Architecture of the pretrained model (deprecated,
            kept for backwards compatibility but not used). The model architecture
            is automatically loaded from the checkpoint.
        batch_size (int): Batch size for embedding generation. Default is 64.
        **kwargs: Additional arguments passed to lightly_train.embed().
            Supported kwargs include: image_size, num_workers, accelerator, etc.

    Returns:
        str: Path to the saved embeddings file.

    Raises:
        ImportError: If lightly-train is not installed.
        FileNotFoundError: If data_dir or model_path does not exist.

    Note:
        The model_path should point to a .ckpt file from the training output,
        typically located at: output_dir/checkpoints/last.ckpt

    Example:
        >>> embeddings_path = lightly_embed_images(
        ...     data_dir="path/to/images",
        ...     model_path="output_dir/checkpoints/last.ckpt",
        ...     output_path="embeddings.pt",
        ...     batch_size=32
        ... )
        >>> print(f"Embeddings saved to: {embeddings_path}")
    """
    if not LIGHTLY_TRAIN_AVAILABLE:
        raise ImportError(
            "lightly-train is not installed. Please install it with: "
            "pip install lightly-train"
        )

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file does not exist: {model_path}")

    logger.info(f"Generating embeddings for images in: {data_dir}")
    logger.info(f"Using pretrained model: {model_path}")

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Generate embeddings using Lightly Train
    # Note: model_architecture is not used - it's inferred from the checkpoint
    lightly_train.embed(
        out=output_path,
        data=data_dir,
        checkpoint=model_path,
        batch_size=batch_size,
        **kwargs,
    )

    logger.info(f"Embeddings saved to: {output_path}")
    return output_path
