"""Training data export and augmentation utilities."""

# Standard Library
import contextlib
import glob
import json
import logging
import math
import os
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Third-Party Libraries
import geopandas as gpd
import numpy as np
import rasterio
import rasterio.transform
import torch
from PIL import Image
from rasterio import features
from rasterio.windows import Window
from shapely.geometry import Polygon, box
from .._raster_profile import (
    _clear_incompatible_nodata,
    _clear_predicted_nodata,
    _contains_nodata,
    _use_geotiff_driver,
)
from ..progress import tqdm

logger = logging.getLogger(__name__)


def _read_vector_data(path: Any) -> gpd.GeoDataFrame:
    """Read vector data, using read_vector for GeoParquet and remote URLs."""
    path_str = str(path)
    ext = os.path.splitext(path_str.split("?", 1)[0])[1].lower()
    if ext in (".parquet", ".pq", ".geoparquet") or path_str.startswith(
        ("http://", "https://")
    ):
        from .raster import read_vector

        return read_vector(path_str)
    return gpd.read_file(path)


def _query_intersecting(gdf: gpd.GeoDataFrame, geom: Any) -> gpd.GeoDataFrame:
    """Filter rows of *gdf* intersecting *geom* using its spatial index."""
    if gdf.empty:
        return gdf.iloc[0:0]
    try:
        idx = gdf.sindex.query(geom, predicate="intersects")
        if len(idx) == 0:
            return gdf.iloc[0:0]
        return gdf.iloc[np.sort(idx)]
    except Exception:
        return gdf[gdf.intersects(geom)]


def _compute_feature_pixel_bbox(
    feature_geom: Any,
    clip_bounds: Any,
    window_transform: Any,
    tile_size_x: int,
    tile_size_y: int,
    rotation_angle: float = 0.0,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute a feature's pixel bounding box inside a chip, applying rotation.

    Preserves exact original pixel coordinates when ``rotation_angle == 0``.
    When ``rotation_angle != 0``, transforms the clipped geometry into pixel
    coordinates, rotates it counterclockwise by ``rotation_angle`` degrees
    around the chip center ``(tile_size_x / 2, tile_size_y / 2)`` (matching
    ``torchvision.transforms.functional.rotate`` and ``np.rot90``), clips to
    the chip extent, and returns ``(xmin, ymin, xmax, ymax)``.
    """
    clipped = feature_geom.intersection(clip_bounds)
    if clipped.is_empty:
        return None

    if rotation_angle == 0:
        minx_f, miny_f, maxx_f, maxy_f = clipped.bounds
        col_min, row_min = ~window_transform * (minx_f, maxy_f)
        col_max, row_max = ~window_transform * (maxx_f, miny_f)
        xmin = max(0, min(tile_size_x, int(col_min)))
        ymin = max(0, min(tile_size_y, int(row_min)))
        xmax = max(0, min(tile_size_x, int(col_max)))
        ymax = max(0, min(tile_size_y, int(row_max)))
    else:
        from shapely.ops import transform as shapely_transform

        inv_transform = ~window_transform
        a, b, c, d, e, f = (
            inv_transform.a,
            inv_transform.b,
            inv_transform.c,
            inv_transform.d,
            inv_transform.e,
            inv_transform.f,
        )
        rad = math.radians(float(rotation_angle))
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        if abs(cos_a) < 1e-12:
            cos_a = 0.0
        if abs(sin_a) < 1e-12:
            sin_a = 0.0
        cx = tile_size_x / 2.0
        cy = tile_size_y / 2.0

        def _to_rotated_pixel(x, y, z=None):
            col = a * x + b * y + c
            row = d * x + e * y + f
            dx = col - cx
            dy = row - cy
            rx = cx + dx * cos_a + dy * sin_a
            ry = cy - dx * sin_a + dy * cos_a
            return (rx, ry) if z is None else (rx, ry, z)

        rot_geom = shapely_transform(_to_rotated_pixel, clipped)
        rot_geom = rot_geom.intersection(box(0, 0, tile_size_x, tile_size_y))
        if rot_geom.is_empty:
            return None
        xmin_f, ymin_f, xmax_f, ymax_f = rot_geom.bounds
        eps = 1e-9
        xmin = max(0, min(tile_size_x, math.floor(xmin_f + eps)))
        ymin = max(0, min(tile_size_y, math.floor(ymin_f + eps)))
        xmax = max(0, min(tile_size_x, math.ceil(xmax_f - eps)))
        ymax = max(0, min(tile_size_y, math.ceil(ymax_f - eps)))

    if xmax - xmin < 1 or ymax - ymin < 1:
        return None
    return xmin, ymin, xmax, ymax


__all__ = [
    "get_default_augmentation_transforms",
    "export_geotiff_tiles",
    "export_geotiff_tiles_batch",
    "export_training_data",
    "flipnslide_augmentation",
    "export_flipnslide_tiles",
    "spatial_train_val_test_split",
    "validate_training_dataset",
]


def get_default_augmentation_transforms(
    tile_size: int = 256,
    include_normalize: bool = False,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> Any:
    """
    Get default data augmentation transforms for geospatial imagery using albumentations.

    This function returns a composition of augmentation transforms commonly used
    for remote sensing and geospatial data. The transforms include geometric
    transformations (flips, rotations) and photometric adjustments (brightness,
    contrast, saturation).

    Args:
        tile_size (int): Target size for tiles. Defaults to 256.
        include_normalize (bool): Whether to include normalization transform.
            Defaults to False. Set to True if using for training with pretrained models.
        mean (tuple): Mean values for normalization (RGB). Defaults to ImageNet values.
        std (tuple): Standard deviation for normalization (RGB). Defaults to ImageNet values.

    Returns:
        albumentations.Compose: A composition of augmentation transforms.

    Example:
        >>> import albumentations as A
        >>> # Get default transforms
        >>> transform = get_default_augmentation_transforms()
        >>> # Apply to image and mask
        >>> augmented = transform(image=image, mask=mask)
        >>> aug_image = augmented['image']
        >>> aug_mask = augmented['mask']
    """
    try:
        import albumentations as A
    except ImportError:
        raise ImportError(
            "albumentations is required for data augmentation. "
            "Install it with: pip install albumentations"
        )

    from .._albu_compat import make_gauss_noise

    transforms_list = [
        # Geometric transforms
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=45,
            border_mode=0,
            p=0.5,
        ),
        # Photometric transforms
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5,
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.3,
        ),
        make_gauss_noise(var_limit=(10.0, 50.0), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    ]

    # Add normalization if requested
    if include_normalize:
        transforms_list.append(A.Normalize(mean=mean, std=std))

    return A.Compose(transforms_list)


def flipnslide_augmentation(
    image,
    tile_size=256,
    output_format="numpy",
    crop_to_multiple=True,
):
    """
    Apply Flip-n-Slide tiling strategy for geospatial imagery data augmentation.

    This function implements the Flip-n-Slide algorithm from "A Concise Tiling
    Strategy for Preserving Spatial Context in Earth Observation Imagery" by
    Abrahams et al., presented at the ML4RS workshop at ICLR 2024 (best short
    paper). The strategy generates overlapping tiles with diverse augmentations
    while eliminating redundant pixel representations.

    The algorithm produces two sets of tiles:

    1. **Standard overlapping tiles** with half-stride (stride = tile_size / 2)
       and rotational augmentations determined by grid position:

       - Even row, even col: identity (no augmentation)
       - Odd row, even col: 180 degree rotation
       - Even row, odd col: 90 degree rotation
       - Odd row, odd col: 270 degree rotation

    2. **Inner offset tiles** extracted from the image interior (inset by
       tile_size / 2 from each edge) with the same half-stride, applying flip
       and rotation augmentations:

       - Even row, even col: horizontal flip
       - Even row, odd col: vertical flip
       - Odd row, odd col: 90 degree rotation + horizontal flip
       - Odd row, even col: 90 degree rotation + vertical flip

    Args:
        image (Union[str, numpy.ndarray]): Input image as a numpy array of
            shape ``(channels, height, width)`` or a file path to a raster
            readable by rasterio.
        tile_size (int, optional): Size of each square tile in pixels.
            Defaults to 256.
        output_format (str, optional): ``"numpy"`` to return a
            :class:`numpy.ndarray` or ``"torch"`` to return a
            :class:`torch.Tensor`. Defaults to ``"numpy"``.
        crop_to_multiple (bool, optional): If ``True``, crop the image to the
            nearest dimensions that are multiples of *tile_size* before tiling.
            Defaults to ``True``.

    Returns:
        Tuple[Union[numpy.ndarray, torch.Tensor], List[int]]:
            - **tiles** -- Array of shape
              ``(num_tiles, channels, tile_size, tile_size)``.
            - **augmentation_indices** -- List of integers indicating the
              augmentation applied to each tile:

              - 0: Identity (no augmentation)
              - 1: 180 degree rotation
              - 2: 90 degree rotation
              - 3: 270 degree rotation
              - 4: Horizontal flip
              - 5: Vertical flip
              - 6: 90 degree rotation + horizontal flip
              - 7: 90 degree rotation + vertical flip

    Example:
        >>> import numpy as np
        >>> image = np.random.rand(3, 512, 512)
        >>> tiles, aug_indices = flipnslide_augmentation(image, tile_size=256)
        >>> print(f"Generated {tiles.shape[0]} tiles of shape {tiles.shape[1:]}")
        >>> print(f"Augmentation types used: {sorted(set(aug_indices))}")

    References:
        Abrahams, E., Snow, T., Siegfried, M. R., & Perez, F. (2024).
        *A Concise Tiling Strategy for Preserving Spatial Context in Earth
        Observation Imagery*. ML4RS Workshop @ ICLR 2024.
        https://doi.org/10.48550/arXiv.2404.10927
    """
    # Load image if path provided
    if isinstance(image, str):
        import rasterio

        with rasterio.open(image) as src:
            image = src.read()

    # Ensure numpy array
    if not isinstance(image, np.ndarray):
        try:
            image = image.cpu().numpy()
        except AttributeError:
            image = np.asarray(image)

    # Validate input shape
    if image.ndim != 3:
        raise ValueError(
            f"Image must be a 3-D array (channels, height, width), "
            f"got shape {image.shape}"
        )

    channels, height, width = image.shape

    # Crop to nearest multiple of tile_size if requested
    if crop_to_multiple:
        new_height = (height // tile_size) * tile_size
        new_width = (width // tile_size) * tile_size
        if new_height == 0 or new_width == 0:
            raise ValueError(
                f"Image size ({height}x{width}) is smaller than "
                f"tile_size ({tile_size})"
            )
        if new_height < height or new_width < width:
            image = image[:, :new_height, :new_width]
            height, width = new_height, new_width

    # Check if image is large enough for tiling
    if height < tile_size or width < tile_size:
        raise ValueError(
            f"Image size ({height}x{width}) is smaller than " f"tile_size ({tile_size})"
        )

    tiles = []
    augmentation_indices = []

    # Half-stride for overlapping tiles
    stride = tile_size // 2

    # ------------------------------------------------------------------
    # Stage 1: Standard overlapping tiles with rotational augmentations
    # ------------------------------------------------------------------
    for idx_h, row in enumerate(range(0, height - tile_size + 1, stride)):
        for idx_w, col in enumerate(range(0, width - tile_size + 1, stride)):
            tile = image[:, row : row + tile_size, col : col + tile_size]

            if idx_h % 2 == 0 and idx_w % 2 == 0:
                # Identity
                aug_tile = tile.copy()
                aug_idx = 0
            elif idx_h % 2 == 1 and idx_w % 2 == 0:
                # 180 degree rotation
                aug_tile = np.rot90(tile, 2, axes=(1, 2)).copy()
                aug_idx = 1
            elif idx_h % 2 == 0 and idx_w % 2 == 1:
                # 90 degree rotation
                aug_tile = np.rot90(tile, 1, axes=(1, 2)).copy()
                aug_idx = 2
            else:
                # 270 degree rotation
                aug_tile = np.rot90(tile, 3, axes=(1, 2)).copy()
                aug_idx = 3

            tiles.append(aug_tile)
            augmentation_indices.append(aug_idx)

    # ------------------------------------------------------------------
    # Stage 2: Inner offset tiles with flip + rotation augmentations
    # The inner image is inset by tile_size/2 from each edge, matching the
    # original FlipnSlide implementation.
    # ------------------------------------------------------------------
    inset = tile_size // 2
    if height - 2 * inset >= tile_size and width - 2 * inset >= tile_size:
        inner_image = image[:, inset : height - inset, inset : width - inset]
        inner_height = inner_image.shape[1]
        inner_width = inner_image.shape[2]

        for idx_h, row in enumerate(range(0, inner_height - tile_size + 1, stride)):
            for idx_w, col in enumerate(range(0, inner_width - tile_size + 1, stride)):
                tile = inner_image[:, row : row + tile_size, col : col + tile_size]

                if idx_h % 2 == 0 and idx_w % 2 == 0:
                    # Horizontal flip
                    aug_tile = tile[:, :, ::-1].copy()
                    aug_idx = 4
                elif idx_h % 2 == 0 and idx_w % 2 == 1:
                    # Vertical flip
                    aug_tile = tile[:, ::-1, :].copy()
                    aug_idx = 5
                elif idx_h % 2 == 1 and idx_w % 2 == 1:
                    # 90 degree rotation + horizontal flip
                    aug_tile = np.rot90(tile, 1, axes=(1, 2))
                    aug_tile = aug_tile[:, :, ::-1].copy()
                    aug_idx = 6
                else:
                    # 90 degree rotation + vertical flip
                    aug_tile = np.rot90(tile, 1, axes=(1, 2))
                    aug_tile = aug_tile[:, ::-1, :].copy()
                    aug_idx = 7

                tiles.append(aug_tile)
                augmentation_indices.append(aug_idx)

    # Stack into array
    tiles_array = np.stack(tiles, axis=0)

    # Optionally convert to torch tensor
    if output_format == "torch":
        tiles_array = torch.from_numpy(tiles_array)
    elif output_format != "numpy":
        raise ValueError(
            f"output_format must be 'numpy' or 'torch', got '{output_format}'"
        )

    return tiles_array, augmentation_indices


def export_flipnslide_tiles(
    in_raster,
    out_folder,
    in_class_data=None,
    tile_size=256,
    output_format="tif",
    crop_to_multiple=True,
    quiet=False,
):
    """
    Export georeferenced tiles using the Flip-n-Slide augmentation strategy.

    This function applies the Flip-n-Slide tiling algorithm to an image raster
    (and optionally a corresponding label/mask raster), preserving spatial
    relationships and geospatial information. Each tile is saved as an
    individual GeoTIFF file with proper CRS and geotransform.

    Args:
        in_raster (str): Path to the input raster image.
        out_folder (str): Path to the output folder where tiles will be saved.
        in_class_data (str, optional): Path to a classification/mask file.
            Can be a raster file (GeoTIFF, etc.) or vector file (GeoJSON,
            Shapefile, etc.). When provided, matching mask tiles are generated
            with identical augmentations. Vector files are rasterized to match
            the input raster dimensions and CRS. Defaults to None.
        tile_size (int, optional): Size of each square tile in pixels.
            Defaults to 256.
        output_format (str, optional): File extension for the output tiles
            (e.g., ``"tif"``). Defaults to ``"tif"``.
        crop_to_multiple (bool, optional): If ``True``, crop the image to the
            nearest dimensions that are multiples of *tile_size* before tiling.
            Defaults to ``True``.
        quiet (bool, optional): If ``True``, suppress progress output.
            Defaults to ``False``.

    Returns:
        dict: Statistics dictionary with keys:

            - ``'total_tiles'`` -- Number of tiles generated.
            - ``'tile_size'`` -- Size of each tile.
            - ``'augmentation_counts'`` -- Count of each augmentation type.
            - ``'output_folder'`` -- Path to the output folder.
            - ``'has_labels'`` -- Whether label tiles were generated.

    Example:
        >>> stats = export_flipnslide_tiles("image.tif", "output_tiles/")
        >>> print(f"Generated {stats['total_tiles']} tiles")

        >>> stats = export_flipnslide_tiles(
        ...     "image.tif", "output_tiles/",
        ...     in_class_data="mask.tif", tile_size=512,
        ... )

    Notes:
        Both input raster and class data (if provided) must share the same CRS
        and spatial extent for proper alignment.

        Label tiles keep the nodata value of the input raster unless it is also a
        class value, which would hide those pixels. All label tiles get the same
        nodata value.
    """
    from collections import Counter

    logging.getLogger("rasterio").setLevel(logging.ERROR)

    # Create output directories
    os.makedirs(out_folder, exist_ok=True)
    image_dir = os.path.join(out_folder, "images")
    os.makedirs(image_dir, exist_ok=True)

    has_labels = in_class_data is not None
    if has_labels:
        label_dir = os.path.join(out_folder, "labels")
        os.makedirs(label_dir, exist_ok=True)

    with rasterio.open(in_raster) as src:
        if not quiet:
            logger.info(f"Input raster: {in_raster}")
            logger.info(f"  CRS: {src.crs}")
            logger.info(f"  Dimensions: {src.width} x {src.height}")
            logger.info(f"  Bands: {src.count}")

        image_data = src.read()

        # Read class data if provided (handle both raster and vector)
        class_data = None
        class_nodata = None
        if has_labels:
            # Detect if input is raster or vector
            is_class_data_raster = False
            file_ext = Path(in_class_data).suffix.lower()

            # Common raster extensions
            if file_ext in [".tif", ".tiff", ".img", ".jp2", ".png", ".bmp", ".gif"]:
                try:
                    with rasterio.open(in_class_data) as test_src:
                        is_class_data_raster = True
                except Exception:
                    is_class_data_raster = False
            else:
                # Common vector extensions
                vector_extensions = [
                    ".geojson",
                    ".json",
                    ".shp",
                    ".gpkg",
                    ".fgb",
                    ".parquet",
                    ".geoparquet",
                ]
                if file_ext in vector_extensions:
                    is_class_data_raster = False
                else:
                    # Unknown extension - try raster first, then vector
                    try:
                        with rasterio.open(in_class_data) as test_src:
                            is_class_data_raster = True
                    except Exception:
                        is_class_data_raster = False

            if is_class_data_raster:
                # Handle raster class data
                with rasterio.open(in_class_data) as class_src:
                    if class_src.crs != src.crs:
                        raise ValueError(
                            f"CRS mismatch: image ({src.crs}) vs mask ({class_src.crs})"
                        )
                    if (class_src.width != src.width) or (
                        class_src.height != src.height
                    ):
                        raise ValueError(
                            f"Dimension mismatch: image "
                            f"({src.width}x{src.height}) vs mask "
                            f"({class_src.width}x{class_src.height})"
                        )
                    class_data = class_src.read()
                    class_nodata = class_src.nodata
                    if not quiet:
                        logger.info(f"  Class data (raster): {in_class_data}")
            else:
                # Handle vector class data
                try:
                    gdf = _read_vector_data(in_class_data)
                    if not quiet:
                        logger.info(f"  Class data (vector): {in_class_data}")
                        logger.info(f"    Loaded {len(gdf)} features")
                        logger.info(f"    Vector CRS: {gdf.crs}")

                    # Reproject to match raster CRS if needed
                    if gdf.crs != src.crs:
                        if not quiet:
                            logger.info(f"    Reprojecting from {gdf.crs} to {src.crs}")
                        gdf = gdf.to_crs(src.crs)

                    # Rasterize vector data to match raster dimensions
                    if len(gdf) > 0:
                        # Create binary mask: 1 for features, 0 for background
                        geometries = [
                            (geom, 1) for geom in gdf.geometry if geom is not None
                        ]
                        if geometries:
                            rasterized = features.rasterize(
                                geometries,
                                out_shape=(src.height, src.width),
                                transform=src.transform,
                                fill=0,
                                all_touched=True,
                                dtype=np.uint8,
                            )
                            # Reshape to match expected format (bands, height, width)
                            class_data = rasterized.reshape(1, src.height, src.width)
                        else:
                            # No valid geometries, create empty mask
                            class_data = np.zeros(
                                (1, src.height, src.width), dtype=np.uint8
                            )
                    else:
                        # Empty geodataframe, create empty mask
                        class_data = np.zeros(
                            (1, src.height, src.width), dtype=np.uint8
                        )

                except Exception as e:
                    raise ValueError(
                        f"Could not read {in_class_data} as vector file: {e}"
                    )

        # Apply FlipnSlide augmentation
        image_tiles, aug_indices = flipnslide_augmentation(
            image_data, tile_size=tile_size, crop_to_multiple=crop_to_multiple
        )

        class_tiles = None
        if has_labels:
            class_tiles, _ = flipnslide_augmentation(
                class_data, tile_size=tile_size, crop_to_multiple=crop_to_multiple
            )

        if not quiet:
            logger.info(
                f"Generated {len(image_tiles)} tiles with " f"Flip-n-Slide augmentation"
            )

        # Determine cropped dimensions for geo-transform calculation
        _channels, orig_h, orig_w = image_data.shape
        if crop_to_multiple:
            height = (orig_h // tile_size) * tile_size
            width = (orig_w // tile_size) * tile_size
        else:
            height, width = orig_h, orig_w

        transform = src.transform
        stride = tile_size // 2
        inset = tile_size // 2

        # Build tile positions mirroring flipnslide_augmentation order
        tile_positions = []

        # Stage 1 - standard overlapping tiles
        for row in range(0, height - tile_size + 1, stride):
            for col in range(0, width - tile_size + 1, stride):
                tile_positions.append((row, col))

        # Stage 2 - inner offset tiles
        inner_h = height - 2 * inset
        inner_w = width - 2 * inset
        if inner_h >= tile_size and inner_w >= tile_size:
            for row in range(0, inner_h - tile_size + 1, stride):
                for col in range(0, inner_w - tile_size + 1, stride):
                    tile_positions.append((inset + row, inset + col))

        # Augmentation label names for filenames
        aug_names = {
            0: "identity",
            1: "rot180",
            2: "rot90",
            3: "rot270",
            4: "hflip",
            5: "vflip",
            6: "rot90_hflip",
            7: "rot90_vflip",
        }

        # Labels take the nodata value of the image unless it is also a class. This
        # is decided once so that all label tiles agree. A value that the class
        # raster itself declares as nodata marks missing labels and is kept.
        label_nodata = {"nodata": src.nodata}
        if class_tiles is not None:
            _clear_incompatible_nodata(label_nodata, class_tiles.dtype)
            if class_nodata is None or not _contains_nodata(
                np.asarray(class_nodata), label_nodata["nodata"]
            ):
                _clear_predicted_nodata(label_nodata, class_tiles)

        # Save tiles
        for i, (tile_row, tile_col) in enumerate(tile_positions):
            tile_transform = rasterio.transform.from_bounds(
                transform.c + tile_col * transform.a,
                transform.f + (tile_row + tile_size) * transform.e,
                transform.c + (tile_col + tile_size) * transform.a,
                transform.f + tile_row * transform.e,
                tile_size,
                tile_size,
            )

            image_profile = src.profile.copy()
            _use_geotiff_driver(image_profile)
            image_profile.update(
                {
                    "height": tile_size,
                    "width": tile_size,
                    "count": image_tiles.shape[1],
                    "transform": tile_transform,
                }
            )

            aug_label = aug_names.get(aug_indices[i], str(aug_indices[i]))
            fname = f"tile_{i:06d}_{aug_label}.{output_format}"

            image_path = os.path.join(image_dir, fname)
            with rasterio.open(image_path, "w", **image_profile) as dst:
                dst.write(image_tiles[i])

            if has_labels:
                class_profile = image_profile.copy()
                class_profile.update(
                    {
                        "count": class_tiles.shape[1],
                        "dtype": class_tiles.dtype,
                        **label_nodata,
                    }
                )
                class_path = os.path.join(label_dir, fname)
                with rasterio.open(class_path, "w", **class_profile) as dst:
                    dst.write(class_tiles[i])

    # Statistics
    aug_counts = Counter(aug_indices)
    stats = {
        "total_tiles": len(image_tiles),
        "tile_size": tile_size,
        "augmentation_counts": dict(aug_counts),
        "output_folder": out_folder,
        "has_labels": has_labels,
    }

    if not quiet:
        logger.info("--- Flip-n-Slide Export Summary ---")
        logger.info(f"  Total tiles : {stats['total_tiles']}")
        logger.info(f"  Tile size   : {tile_size}x{tile_size}")
        logger.info(f"  Augmentations: {dict(aug_counts)}")
        if has_labels:
            logger.info("  Exported both image and label tiles")
        else:
            logger.info("  Exported image tiles only")

    return stats


# ---------------------------------------------------------------------------
# Private helpers for export_geotiff_tiles / export_training_data
# ---------------------------------------------------------------------------


def _detect_class_data_type(in_class_data, quiet=False):
    """Detect whether classification data is raster or vector.

    Args:
        in_class_data: Path to the classification data file.
        quiet: If True, suppress log messages.

    Returns:
        bool: True if the data is raster, False if vector or unknown.
    """
    if in_class_data is None or not isinstance(in_class_data, str):
        return False

    file_ext = Path(in_class_data).suffix.lower()
    raster_exts = [".tif", ".tiff", ".img", ".jp2", ".png", ".bmp", ".gif"]

    if file_ext in raster_exts:
        try:
            with rasterio.open(in_class_data) as src:
                if not quiet:
                    logger.info(f"Detected in_class_data as raster: {in_class_data}")
                    logger.info(f"Raster CRS: {src.crs}")
                    logger.info(f"Raster dimensions: {src.width} x {src.height}")
                return True
        except Exception:
            if not quiet:
                logger.info(
                    f"Unable to open {in_class_data} as raster, trying as vector"
                )
            return False

    return False


def _validate_class_to_id(class_to_id):
    """Validate and normalize a user-supplied ``class_to_id`` mapping.

    Args:
        class_to_id: Mapping from original class values to target integer IDs
            in ``[0, 255]`` (``0`` represents background).

    Returns:
        dict: Normalized ``class_to_id`` mapping with Python ``int`` values.

    Raises:
        ValueError: If *class_to_id* is not a non-empty mapping or contains
            non-integer or out-of-range target IDs.
    """
    if not isinstance(class_to_id, Mapping) or len(class_to_id) == 0:
        raise ValueError(
            "class_to_id must be a non-empty mapping from class values to "
            "integer IDs in [0, 255]."
        )

    normalized = {}
    for raw_key, raw_val in class_to_id.items():
        if isinstance(raw_val, (bool, np.bool_)) or not isinstance(
            raw_val, (int, np.integer)
        ):
            raise ValueError(
                f"class_to_id target ID for {raw_key!r} must be an integer "
                f"in [0, 255], got {raw_val!r}."
            )
        target_id = int(raw_val)
        if not (0 <= target_id <= 255):
            raise ValueError(
                f"class_to_id target ID for {raw_key!r} must be in [0, 255], "
                f"got {target_id}."
            )

        key = (
            int(raw_key)
            if isinstance(raw_key, np.integer)
            and not isinstance(raw_key, (bool, np.bool_))
            else raw_key
        )
        normalized[key] = target_id

    return normalized


def _ensure_unclassified_entry(class_to_id, unclassified_id):
    """Ensure a positive *unclassified_id* has an entry in *class_to_id*.

    Returns a copy with a disambiguated ``'unclassified'`` key added only when
    *unclassified_id* is positive and not already present among the mapping
    values. Idempotent when reused on subsequent runs.
    """
    result = dict(class_to_id)
    if unclassified_id > 0 and unclassified_id not in {int(v) for v in result.values()}:
        unclassified_name = "unclassified"
        while unclassified_name in result:
            unclassified_name += "_"
        result[unclassified_name] = int(unclassified_id)
    return result


def _build_class_to_id(unique_classes, remap_classes=True):
    """Build a ``class_to_id`` mapping from sorted unique class values.

    Args:
        unique_classes: Ordered iterable of unique class values.
        remap_classes: If True, assign consecutive 1-based IDs ``1..N``.
            If False, preserve original integer class values in ``[0, 255]``.

    Returns:
        dict: Mapping from class value to integer class ID.

    Raises:
        ValueError: If *remap_classes* is False and any class value is not an
            integer in ``[0, 255]``.
    """
    if remap_classes:
        return {cls: i + 1 for i, cls in enumerate(unique_classes)}

    class_to_id = {}
    for cls in unique_classes:
        if isinstance(cls, (bool, np.bool_)):
            raise ValueError(
                f"remap_classes=False requires integer class values in [0, 255], "
                f"but found {cls!r}. Use remap_classes=True or pass an explicit "
                "class_to_id mapping."
            )
        if isinstance(cls, (int, np.integer)):
            val = int(cls)
        elif (
            isinstance(cls, (float, np.floating))
            and np.isfinite(cls)
            and cls == int(cls)
        ):
            val = int(cls)
        else:
            raise ValueError(
                f"remap_classes=False requires integer class values in [0, 255], "
                f"but found {cls!r}. Use remap_classes=True or pass an explicit "
                "class_to_id mapping."
            )
        if not (0 <= val <= 255):
            raise ValueError(
                f"remap_classes=False requires integer class values in [0, 255], "
                f"but found {val}. Use remap_classes=True or pass an explicit "
                "class_to_id mapping."
            )
        class_to_id[val] = val
    return class_to_id


def _validate_unclassified_id(unclassified_id):
    """Validate an optional ``unclassified_id`` fallback class ID in ``[0, 255]``."""
    if isinstance(unclassified_id, (bool, np.bool_)) or not isinstance(
        unclassified_id, (int, np.integer)
    ):
        raise ValueError(
            "unclassified_id must be an integer in [0, 255], "
            f"got {unclassified_id!r}."
        )
    val = int(unclassified_id)
    if not (0 <= val <= 255):
        raise ValueError(f"unclassified_id must be in [0, 255], got {val}.")
    return val


def _extract_positive_raster_values(block, remap_classes=True):
    """Extract positive unique values from a raster block.

    When ``remap_classes`` is False, floating-point blocks keep their raw float
    values so fractional values such as ``1.5`` are rejected by
    ``_build_class_to_id`` rather than silently truncated to integers, while
    integer-valued floats such as ``1.0`` remain valid.
    """
    vals = np.unique(block)
    if np.issubdtype(vals.dtype, np.floating):
        pos = vals[np.isfinite(vals) & (vals > 0)]
        if remap_classes:
            return [iv for v in pos if (iv := int(v)) > 0]
        return [float(v) for v in pos]
    pos = vals[vals > 0]
    return [int(v) for v in pos]


def _canonical_id_to_name(class_to_id):
    """Return a canonical ``{target_id: str(first_source_name)}`` mapping."""
    id_to_name = {}
    for class_val, class_id in class_to_id.items():
        cid = int(class_id)
        if cid > 0 and cid not in id_to_name:
            id_to_name[cid] = str(class_val)
    return id_to_name


def _build_coco_categories(class_to_id):
    """Build COCO category dicts from a ``class_to_id`` mapping.

    Skips background entries (target ID 0) and deduplicates by target ID when
    multiple raw class values map to the same output class ID.
    """
    categories = []
    seen_ids = set()
    for class_val, class_id in sorted(
        class_to_id.items(), key=lambda item: int(item[1])
    ):
        cid = int(class_id)
        if cid <= 0 or cid in seen_ids:
            continue
        seen_ids.add(cid)
        categories.append(
            {
                "id": cid,
                "name": str(class_val),
                "supercategory": "object",
            }
        )
    return categories


def _build_yolo_class_names(class_to_id):
    """Build 0-based YOLO ``classes.txt`` names aligned with ``class_id - 1``.

    When class IDs are non-contiguous (e.g. ``{1: 1, 2: 2, 4: 4}``), missing
    intermediate slots are filled with ``class_<id>`` placeholders so that
    0-based YOLO class indices in label files always match the line numbers in
    ``classes.txt``.
    """
    id_to_name = {}
    for class_val, class_id in sorted(
        class_to_id.items(), key=lambda item: int(item[1])
    ):
        cid = int(class_id)
        if cid > 0 and cid not in id_to_name:
            id_to_name[cid] = str(class_val)
    if not id_to_name:
        return []
    max_id = max(id_to_name)
    return [id_to_name.get(cid, f"class_{cid}") for cid in range(1, max_id + 1)]


def _load_class_data_raster(
    class_raster_path,
    src_crs,
    quiet=False,
    metadata_format=None,
    remap_classes=True,
    class_to_id=None,
):
    """Load raster classification data and build a class mapping.

    Args:
        class_raster_path: Path to the raster classification file.
        src_crs: CRS of the source raster for comparison.
        quiet: If True, suppress log messages.
        metadata_format: Annotation format string (e.g. ``"COCO"``).
        remap_classes: If True, remap unique positive pixel values to
            consecutive 1-based IDs. If False, preserve original integer pixel
            values in ``[1, 255]``. Ignored when *class_to_id* is provided.
        class_to_id: Optional explicit mapping from raster pixel values to
            output class IDs in ``[0, 255]``.

    Returns:
        Tuple[dict, list]: A tuple of ``(class_to_id, coco_categories)`` where
        *coco_categories* is a list of category dicts (empty when *metadata_format*
        is not ``"COCO"``).
    """
    validated_mapping = (
        _validate_class_to_id(class_to_id) if class_to_id is not None else None
    )
    coco_categories = []
    with rasterio.open(class_raster_path) as class_src:
        if class_src.crs != src_crs:
            warnings.warn(
                f"CRS mismatch: Class raster ({class_src.crs}) doesn't match "
                f"input raster ({src_crs}). Results may be misaligned."
            )

        if validated_mapping is not None:
            resolved_class_to_id = validated_mapping
            if not quiet:
                logger.info(
                    f"Using provided class_to_id mapping: {resolved_class_to_id}"
                )
        else:
            # Scan at full resolution block by block so rare classes are not dropped
            unique_set = set()
            for _, window in class_src.block_windows(1):
                block = class_src.read(1, window=window)
                unique_set.update(
                    _extract_positive_raster_values(block, remap_classes=remap_classes)
                )
            unique_classes = _sort_class_values(unique_set)

            if not quiet:
                logger.info(
                    f"Found {len(unique_classes)} unique classes in raster: {unique_classes}"
                )

            resolved_class_to_id = _build_class_to_id(
                unique_classes, remap_classes=remap_classes
            )

        if metadata_format == "COCO":
            coco_categories = _build_coco_categories(resolved_class_to_id)

    return resolved_class_to_id, coco_categories


def _sort_class_values(values):
    """Sort class values deterministically, handling NaNs and mixed types."""
    try:
        return sorted(
            values,
            key=lambda v: (
                isinstance(v, (float, np.floating)) and np.isnan(v),
                v,
            ),
        )
    except TypeError:
        return sorted(values, key=lambda v: (str(v), type(v).__name__))


def _load_class_data_vector(
    vector_path,
    src_crs,
    class_value_field="class",
    buffer_radius=0,
    quiet=False,
    metadata_format=None,
    remap_classes=True,
    class_to_id=None,
):
    """Load vector classification data and build a class mapping.

    Args:
        vector_path: Path to the vector classification file.
        src_crs: CRS of the source raster for reprojection.
        class_value_field: Field containing class values.
        buffer_radius: Buffer to apply around features (CRS units).
        quiet: If True, suppress log messages.
        metadata_format: Annotation format string (e.g. ``"COCO"``).
        remap_classes: If True, remap unique class values to consecutive
            1-based IDs. If False, preserve original integer class values in
            ``[0, 255]``. Ignored when *class_to_id* is provided.
        class_to_id: Optional explicit mapping from vector class values to
            output class IDs in ``[0, 255]``.

    Returns:
        Tuple[gpd.GeoDataFrame, dict, list]: A tuple of
        ``(gdf, class_to_id, coco_categories)``.

    Raises:
        ValueError: If the vector data cannot be read or class values are
            invalid for the requested mapping mode.
    """
    validated_mapping = (
        _validate_class_to_id(class_to_id) if class_to_id is not None else None
    )
    coco_categories = []
    try:
        gdf = _read_vector_data(vector_path)
        if not quiet:
            logger.info(f"Loaded {len(gdf)} features from {vector_path}")
            logger.info(f"Vector CRS: {gdf.crs}")

        if gdf.crs != src_crs:
            if not quiet:
                logger.info(f"Reprojecting features from {gdf.crs} to {src_crs}")
            gdf = gdf.to_crs(src_crs)

        if buffer_radius > 0:
            gdf["geometry"] = gdf.buffer(buffer_radius)
            if not quiet:
                logger.info(f"Applied buffer of {buffer_radius} units")

        if validated_mapping is not None:
            resolved_class_to_id = validated_mapping
            if class_value_field not in gdf.columns:
                if not quiet:
                    logger.warning(
                        f"'{class_value_field}' not found in vector data while "
                        "class_to_id was provided. Unmapped features will be "
                        "treated as background (0)."
                    )
            else:
                unmapped = [
                    v
                    for v in gdf[class_value_field].dropna().unique()
                    if v not in resolved_class_to_id
                ]
                if unmapped and not quiet:
                    logger.warning(
                        f"Class values {unmapped} in '{class_value_field}' are "
                        "not in class_to_id and will be treated as background (0)."
                    )
            if metadata_format == "COCO":
                coco_categories = _build_coco_categories(resolved_class_to_id)
        elif class_value_field in gdf.columns:
            unique_classes = _sort_class_values(gdf[class_value_field].unique())
            if not quiet:
                logger.info(
                    f"Found {len(unique_classes)} unique classes: {unique_classes}"
                )
            resolved_class_to_id = _build_class_to_id(
                unique_classes, remap_classes=remap_classes
            )

            if metadata_format == "COCO":
                coco_categories = _build_coco_categories(resolved_class_to_id)
        else:
            if not quiet:
                logger.warning(
                    f"'{class_value_field}' not found in vector data. "
                    "Using default class ID 1."
                )
            resolved_class_to_id = {1: 1}

            if metadata_format == "COCO":
                coco_categories.append(
                    {
                        "id": 1,
                        "name": "object",
                        "supercategory": "object",
                    }
                )

        return gdf, resolved_class_to_id, coco_categories
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Error processing vector data: {e}")


def _collect_batch_class_mapping(
    mask_files,
    class_value_field="class",
    quiet=False,
    preloaded=None,
    remap_classes=True,
    unclassified_id=None,
):
    """Build a single class-to-ID mapping shared by every mask in a batch.

    Scanning every mask up front keeps mask pixel values and COCO/YOLO class
    IDs consistent across image/mask pairs, even when an individual mask does
    not contain all of the classes. Class values are sorted so the mapping is
    also stable from run to run.

    Args:
        mask_files: Iterable of mask file paths (vector and/or raster).
        class_value_field: Field containing class values (vector masks only).
        quiet: If True, suppress log messages.
        preloaded: Optional mapping of mask path to an already loaded
            GeoDataFrame, used instead of re-reading that file from disk.
        remap_classes: If True, remap discovered class values to consecutive
            1-based integer IDs. If False, preserve original integer class
            values in ``[0, 255]``.

    Returns:
        Tuple[dict, int]: ``(class_to_id, unclassified_id)`` where *class_to_id*
        maps each class value to an integer class ID, and
        *unclassified_id* is the ID to assign to features that carry no usable
        class value, whether because the mask has no *class_value_field* column
        or because the value is null. *class_to_id* falls back to ``{1: 1}``
        when no class values could be collected.
    """
    preloaded = preloaded or {}
    class_values = set()
    missing_field = []
    has_null_values = False

    for mask_file in mask_files:
        if mask_file is None:
            continue
        try:
            if _detect_class_data_type(mask_file, quiet=True):
                # Scan at full resolution, block by block. A decimated read can
                # miss a class that only covers a few pixels, and any value
                # missing from the mapping is burned as 0 (i.e. dropped) later.
                with rasterio.open(mask_file) as class_src:
                    for _, window in class_src.block_windows(1):
                        block = class_src.read(1, window=window)
                        class_values.update(
                            _extract_positive_raster_values(
                                block, remap_classes=remap_classes
                            )
                        )
            else:
                gdf = preloaded.get(mask_file)
                if gdf is None:
                    gdf = _read_vector_data(mask_file)
                if class_value_field in gdf.columns:
                    column = gdf[class_value_field]
                    # Null values cannot be used as a class, so they need the
                    # same dedicated ID as features with no class field at all.
                    if column.isna().any():
                        has_null_values = True
                    class_values.update(column.dropna().unique().tolist())
                else:
                    missing_field.append(mask_file)
        except Exception as e:
            if not quiet:
                logger.warning(f"Could not scan classes in {mask_file}: {e}")

    if not class_values:
        resolved_unclassified = (
            int(unclassified_id) if unclassified_id is not None else 1
        )
        if not quiet and missing_field:
            logger.warning(
                f"'{class_value_field}' not found in {len(missing_field)} mask "
                f"file(s). Using default class ID {resolved_unclassified}."
            )
        if resolved_unclassified == 0:
            return {0: 0}, 0
        return {resolved_unclassified: resolved_unclassified}, resolved_unclassified

    sorted_values = _sort_class_values(class_values)

    class_to_id = _build_class_to_id(sorted_values, remap_classes=remap_classes)
    resolved_unclassified_id = (
        int(unclassified_id) if unclassified_id is not None else 1
    )

    if unclassified_id is not None:
        if resolved_unclassified_id > 0:
            class_to_id = _ensure_unclassified_entry(
                class_to_id, resolved_unclassified_id
            )
    elif missing_field or has_null_values:
        # Prefer max(id) + 1 so the unclassified ID never collides with a real
        # class; when class 255 is already taken (e.g. remap_classes=False),
        # fall back to the lowest free uint8 ID in 1..255 instead of wrapping
        # 256 to 0 (background).
        used_ids = {int(v) for v in class_to_id.values()}
        max_id = max(used_ids, default=0)
        if max_id < 255:
            resolved_unclassified_id = max_id + 1
        else:
            free_id = next((cid for cid in range(1, 256) if cid not in used_ids), None)
            if free_id is None:
                raise ValueError(
                    "Cannot allocate a distinct uint8 class ID in [1, 255] for "
                    "unclassified/null features because all 255 IDs are already "
                    "occupied. Fill missing class labels or pass an explicit "
                    "class_to_id and unclassified_id."
                )
            resolved_unclassified_id = free_id
        unclassified_name = "unclassified"
        while unclassified_name in class_to_id:
            unclassified_name += "_"
        class_to_id[unclassified_name] = resolved_unclassified_id
        if not quiet:
            if missing_field:
                logger.warning(
                    f"'{class_value_field}' not found in {len(missing_field)} "
                    "mask file(s)."
                )
            if has_null_values:
                logger.warning(f"Some features have no '{class_value_field}' value.")
            logger.warning(
                f"Those features are assigned class ID {resolved_unclassified_id} "
                f"('{unclassified_name}')."
            )

    if class_to_id and max(class_to_id.values()) > 255:
        # Mask tiles are written as uint8, so IDs above 255 would wrap around
        # and collide with other classes or with the 0 background.
        warnings.warn(
            f"Found {len(class_to_id)} classes across all masks (max ID "
            f"{max(class_to_id.values())}), but mask tiles "
            "are written as uint8, so class IDs above 255 cannot be represented. "
            f"Check that '{class_value_field}' holds class labels rather than "
            "per-feature identifiers."
        )

    if not quiet:
        logger.info(
            f"Found {len(class_to_id)} unique classes across all masks: "
            f"{list(class_to_id.keys())}"
        )

    return class_to_id, resolved_unclassified_id


def _compute_tile_window(x, y, stride_x, stride_y, tile_w, tile_h, src):
    """Compute the pixel window and geospatial bounds for a tile.

    Args:
        x: Tile column index.
        y: Tile row index.
        stride_x: Horizontal stride in pixels.
        stride_y: Vertical stride in pixels.
        tile_w: Tile width in pixels.
        tile_h: Tile height in pixels.
        src: Open rasterio dataset.

    Returns:
        Tuple containing ``(window, window_transform, window_bounds,
        minx, miny, maxx, maxy)``.
    """
    window_x = x * stride_x
    window_y = y * stride_y

    if window_x + tile_w > src.width:
        window_x = max(0, src.width - tile_w)
    if window_y + tile_h > src.height:
        window_y = max(0, src.height - tile_h)

    window = Window(window_x, window_y, tile_w, tile_h)
    window_transform = src.window_transform(window)

    # Rotation lives in the b/d terms. Axis-aligned rasters keep the
    # historical edge formula; rotated ones use the quadrilateral through
    # all four corners (see ``vector.export_tiles_to_geojson``).
    if not _transform_is_rotated(window_transform):
        minx = window_transform[2]
        maxy = window_transform[5]
        maxx = minx + tile_w * window_transform[0]
        miny = maxy + tile_h * window_transform[4]
        minx, maxx = min(minx, maxx), max(minx, maxx)
        miny, maxy = min(miny, maxy), max(miny, maxy)
        window_bounds = box(minx, miny, maxx, maxy)
    else:
        corners = [
            window_transform * (0, 0),
            window_transform * (tile_w, 0),
            window_transform * (tile_w, tile_h),
            window_transform * (0, tile_h),
        ]
        window_bounds = Polygon(corners)
        xs = [corner[0] for corner in corners]
        ys = [corner[1] for corner in corners]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)

    return window, window_transform, window_bounds, minx, miny, maxx, maxy


def _read_tile_array(src, window, indexes=None):
    """Read a tile, padding the part that hangs off the dataset.

    Rasterio's ``boundless=True`` ignores the rotation terms of the affine: it
    shifts the pixels of a rotated raster and divides by zero at 90°. It is
    only used for axis-aligned rasters; a rotated one is padded here.

    Args:
        src: Open rasterio dataset.
        window: Integer-aligned pixel window to read.
        indexes: Band index or indexes to read. Reads all bands when None.

    Returns:
        np.ndarray: The tile, padded with the dataset nodata value (or 0).
    """
    row0, col0 = int(window.row_off), int(window.col_off)
    height, width = int(window.height), int(window.width)
    top, left = max(row0, 0), max(col0, 0)
    bottom, right = min(row0 + height, src.height), min(col0 + width, src.width)
    if (top, left, bottom, right) == (row0, col0, row0 + height, col0 + width):
        return src.read(indexes, window=window)
    if not _transform_is_rotated(src.transform):
        return src.read(indexes, window=window, boundless=True)

    inside = src.read(
        indexes,
        window=Window(left, top, max(right - left, 0), max(bottom - top, 0)),
    )
    fill = 0 if src.nodata is None else src.nodata
    tile = np.full(inside.shape[:-2] + (height, width), fill, dtype=inside.dtype)
    tile[..., top - row0 : bottom - row0, left - col0 : right - col0] = inside
    return tile


def _transform_is_rotated(transform):
    """True when the affine has a rotation or shear term.

    A north-up raster stores that term as exact zeros. A 180° affine from
    ``sin(pi)`` is about 1e-16, so this check is true for it as well.

    Args:
        transform: Affine transform, or None.

    Returns:
        bool: Whether the transform is rotated or sheared.
    """
    return transform is not None and (transform[1] != 0 or transform[3] != 0)


def _rasterize_label_from_raster(
    class_raster_path,
    minx,
    miny,
    maxx,
    maxy,
    tile_size,
    class_to_id,
    window=None,
    image_transform=None,
    window_transform=None,
    image_crs=None,
):
    """Read and remap a label tile from a raster classification source.

    Args:
        class_raster_path: Path to the classification raster, or an already
            open ``rasterio`` dataset reader.
        minx: Minimum x bound.
        miny: Minimum y bound.
        maxx: Maximum x bound.
        maxy: Maximum y bound.
        tile_size: Output tile size in pixels (square).
        class_to_id: Mapping from original class values to new IDs.
        window: Optional pixel window of the tile in the image grid.
        image_transform: Optional transform of the image. When it matches
            the class raster, ``window`` is read directly.
        window_transform: Affine transform of the tile. Used to reproject a
            class raster that is rotated or in another CRS.
        image_crs: Optional CRS of the image, the destination CRS of that
            reprojection. Defaults to the class raster CRS.

    Returns:
        Tuple[np.ndarray, bool]: ``(label_mask, has_features)``.
    """
    with contextlib.ExitStack() as stack:
        if hasattr(class_raster_path, "read") and hasattr(class_raster_path, "bounds"):
            class_src = class_raster_path
        else:
            class_src = stack.enter_context(rasterio.open(class_raster_path))

        crs_differs = (
            window_transform is not None
            and image_crs is not None
            and class_src.crs is not None
            and class_src.crs != image_crs
            # A local/engineering CRS cannot be transformed; its coordinates
            # are compared as they are.
            and all(
                c.is_projected or c.is_geographic for c in (image_crs, class_src.crs)
            )
        )
        same_grid = (
            window is not None
            and image_transform is not None
            and class_src.transform == image_transform
            and not crs_differs
        )
        # from_bounds + read never flips an axis, so only a pair of north-up
        # grids can use it.
        north_up = all(
            t is None or (not _transform_is_rotated(t) and t.a > 0 and t.e < 0)
            for t in (class_src.transform, image_transform)
        )
        src_bounds = class_src.bounds
        if crs_differs:
            # The label is reprojected below, so compare in the class CRS.
            from rasterio.warp import transform_bounds

            minx, miny, maxx, maxy = transform_bounds(
                image_crs, class_src.crs, minx, miny, maxx, maxy
            )
        if (
            minx > max(src_bounds.left, src_bounds.right)
            or maxx < min(src_bounds.left, src_bounds.right)
            or miny > max(src_bounds.top, src_bounds.bottom)
            or maxy < min(src_bounds.top, src_bounds.bottom)
        ):
            return np.zeros((tile_size, tile_size), dtype=np.uint8), False

        if same_grid:
            # Same pixel grid as the image. from_bounds on the tile's
            # geographic bounding box would resample a rotated tile
            # instead of reading its pixels.
            label_data = _read_tile_array(class_src, window, indexes=1)
        elif crs_differs or (not north_up and window_transform is not None):
            # from_bounds on a rotated affine raises at 90° ("Wrong values
            # in DstRect") and samples the wrong pixels at other angles
            # such as 20° and -20°. A 180° affine already matches the
            # source pixels on that path. It cannot change CRS either.
            # Nearest neighbor onto the tile grid keeps class ids.
            from rasterio.crs import CRS
            from rasterio.warp import Resampling, reproject

            label_data = np.zeros((tile_size, tile_size), dtype=class_src.dtypes[0])
            # When both rasters lack CRS metadata, supply a planar placeholder
            # CRS so GDAL resamples using the affine transforms alone.
            src_crs = class_src.crs or image_crs or CRS.from_epsg(3857)
            reproject(
                rasterio.band(class_src, 1),
                label_data,
                src_crs=src_crs,
                dst_transform=window_transform,
                dst_crs=image_crs if crs_differs else src_crs,
                resampling=Resampling.nearest,
            )
        else:
            window_class = rasterio.windows.from_bounds(
                minx, miny, maxx, maxy, class_src.transform
            )
            label_data = class_src.read(
                1,
                window=window_class,
                boundless=True,
                out_shape=(tile_size, tile_size),
            )

        # The warp and the padding of a rotated tile fill uncovered pixels with
        # nodata, which must not become a class. North-up reads keep mapping a
        # nodata value like any other class value.
        nodata_mask = None
        if class_src.nodata is not None and (crs_differs or not north_up):
            nodata_mask = label_data == class_src.nodata

        if class_to_id is not None:
            out_dtype = (
                np.uint8
                if all(
                    isinstance(v, (int, np.integer)) and 0 <= int(v) <= 255
                    for v in class_to_id.values()
                )
                else label_data.dtype
            )
            remapped = np.zeros(label_data.shape, dtype=out_dtype)
            is_numeric_raster = np.issubdtype(label_data.dtype, np.number)
            for orig_val, new_val in class_to_id.items():
                if is_numeric_raster and isinstance(orig_val, str):
                    continue
                remapped[label_data == orig_val] = new_val
            label_mask = remapped
        else:
            label_mask = label_data
        if nodata_mask is not None:
            label_mask[nodata_mask] = 0

        has_features = bool(np.any(label_mask > 0))
        return label_mask, has_features


def _rasterize_label_from_vector(
    gdf,
    window_bounds,
    window_transform,
    tile_size,
    class_value_field,
    class_to_id,
    all_touched=True,
    unclassified_id=1,
):
    """Rasterize vector features into a label mask for a single tile.

    Args:
        gdf: GeoDataFrame of class features.
        window_bounds: Shapely geometry of the tile bounds.
        window_transform: Affine transform of the tile window.
        tile_size: Output tile size in pixels (square).
        class_value_field: Field containing class values.
        class_to_id: Mapping from class values to integer IDs.
        all_touched: Whether to rasterize all touched pixels.
        unclassified_id: Class ID for features with no usable class value.

    Returns:
        Tuple[np.ndarray, bool, gpd.GeoDataFrame, int]: A tuple of
        ``(label_mask, has_features, window_features, error_count)``.
    """
    label_mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
    has_features = False
    errors = 0

    window_features = _query_intersecting(gdf, window_bounds)
    if len(window_features) == 0:
        return label_mask, has_features, window_features, errors

    shapes = []
    for idx, feature in window_features.iterrows():
        if class_value_field in feature:
            class_val = feature[class_value_field]
            class_id = class_to_id.get(class_val, unclassified_id)
        else:
            class_id = unclassified_id

        if class_id == 0:
            continue

        try:
            geom = feature.geometry.intersection(window_bounds)
        except Exception as e:
            logger.error(f"Error intersecting feature {idx}: {e}")
            errors += 1
            continue

        if not geom.is_empty:
            shapes.append((geom, int(class_id)))

    if shapes:
        # Sort ascending by class_id so higher class IDs overwrite lower ones
        # in a single rasterize call (matching np.maximum precedence).
        shapes.sort(key=lambda item: item[1])
        try:
            label_mask = features.rasterize(
                shapes,
                out_shape=(tile_size, tile_size),
                transform=window_transform,
                fill=0,
                all_touched=all_touched,
                dtype=np.uint8,
            )
            has_features = bool(np.any(label_mask > 0))
        except Exception as e:
            logger.error(f"Error rasterizing features: {e}")
            errors += 1

    return label_mask, has_features, window_features, errors


def _clipped_geom_pixel_bounds(geom, window_transform):
    """Pixel bounds of a geometry already clipped to the tile.

    Returns ``(col_min, row_min, col_max, row_max)`` as floats, or ``None``
    when *geom* has no coordinates. A north-up window keeps the historical
    two-corner mapping, so boxes at 0° do not change. On a rotated window
    those corners are not corners of the feature: every vertex is mapped
    into pixel space. Values within 1e-6 of an integer are snapped so
    ``int()`` does not turn ``12 - 1e-14`` into 11.

    Args:
        geom: Shapely geometry in the coordinates of *window_transform*.
        window_transform: Affine transform of the tile window.

    Returns:
        Optional[Tuple[float, float, float, float]]: The pixel bounds.
    """
    inv = ~window_transform
    if inv.b == 0 and inv.d == 0 and inv.a > 0 and inv.e < 0:
        minx_f, miny_f, maxx_f, maxy_f = geom.bounds
        col_min, row_min = inv * (minx_f, maxy_f)
        col_max, row_max = inv * (maxx_f, miny_f)
        return col_min, row_min, col_max, row_max

    import shapely

    coords = shapely.get_coordinates(geom)
    if len(coords) == 0:
        return None
    cols = inv.a * coords[:, 0] + inv.b * coords[:, 1] + inv.c
    rows = inv.d * coords[:, 0] + inv.e * coords[:, 1] + inv.f

    def _snap(value):
        value = float(value)
        nearest = round(value)
        if abs(value - nearest) <= 1e-6:
            return float(nearest)
        return value

    return (
        _snap(cols.min()),
        _snap(rows.min()),
        _snap(cols.max()),
        _snap(rows.max()),
    )


def _create_pascal_voc_annotation(
    window_features,
    tile_index,
    tile_size,
    image_data,
    src_crs,
    window_transform,
    window_bounds,
    class_value_field,
    ann_dir,
    minx,
    miny,
    maxx,
    maxy,
    class_to_id=None,
    unclassified_id=1,
):
    """Create and save a PASCAL VOC XML annotation for a tile.

    Args:
        window_features: GeoDataFrame of features intersecting this tile.
        tile_index: Numeric index for the tile filename.
        tile_size: Tile dimension in pixels (square).
        image_data: Image array ``(bands, h, w)``.
        src_crs: CRS of the source raster.
        window_transform: Affine transform for the tile window.
        window_bounds: Shapely geometry of the tile bounds.
        class_value_field: Field containing class values.
        ann_dir: Directory to write XML annotation files.
        minx: Tile minimum x coordinate.
        miny: Tile minimum y coordinate.
        maxx: Tile maximum x coordinate.
        maxy: Tile maximum y coordinate.
        class_to_id: Optional mapping from class values to integer IDs. When
            provided, features resolving to class ID 0 (background/unmapped)
            are omitted from the annotation.
        unclassified_id: Fallback class ID for unmapped features.
    """
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "images"
    ET.SubElement(root, "filename").text = f"tile_{tile_index:06d}.tif"

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(tile_size)
    ET.SubElement(size, "height").text = str(tile_size)
    ET.SubElement(size, "depth").text = str(image_data.shape[0])

    geo = ET.SubElement(root, "georeference")
    ET.SubElement(geo, "crs").text = str(src_crs)
    ET.SubElement(geo, "transform").text = str(window_transform).replace("\n", "")
    ET.SubElement(geo, "bounds").text = f"{minx}, {miny}, {maxx}, {maxy}"

    id_to_name = _canonical_id_to_name(class_to_id) if class_to_id is not None else None

    for _, feature in window_features.iterrows():
        if class_value_field in feature:
            class_val = feature[class_value_field]
            if class_to_id is not None:
                resolved_id = class_to_id.get(class_val, unclassified_id)
                if resolved_id == 0:
                    continue
                class_name = id_to_name.get(int(resolved_id), str(class_val))
            else:
                class_name = str(class_val)
        else:
            if class_to_id is not None and unclassified_id == 0:
                continue
            class_name = "object"

        geom = feature.geometry.intersection(window_bounds)
        if not geom.is_empty:
            pixel_bounds = _clipped_geom_pixel_bounds(geom, window_transform)
            if pixel_bounds is None:
                continue
            col_min, row_min, col_max, row_max = pixel_bounds

            xmin = max(0, min(tile_size, int(col_min)))
            ymin = max(0, min(tile_size, int(row_min)))
            xmax = max(0, min(tile_size, int(col_max)))
            ymax = max(0, min(tile_size, int(row_max)))

            if xmax > xmin and ymax > ymin:
                obj = ET.SubElement(root, "object")
                ET.SubElement(obj, "name").text = class_name
                ET.SubElement(obj, "difficult").text = "0"

                bbox_el = ET.SubElement(obj, "bndbox")
                ET.SubElement(bbox_el, "xmin").text = str(xmin)
                ET.SubElement(bbox_el, "ymin").text = str(ymin)
                ET.SubElement(bbox_el, "xmax").text = str(xmax)
                ET.SubElement(bbox_el, "ymax").text = str(ymax)

    tree = ET.ElementTree(root)
    xml_path = os.path.join(ann_dir, f"tile_{tile_index:06d}.xml")
    tree.write(xml_path)


def _create_coco_annotation(
    window_features,
    tile_index,
    tile_size,
    src_crs,
    window_transform,
    window_bounds,
    class_value_field,
    class_to_id,
    coco_annotations,
    ann_id,
    unclassified_id=1,
):
    """Append COCO image and annotation entries for a tile.

    Args:
        window_features: GeoDataFrame of features intersecting this tile.
        tile_index: Numeric index for the tile filename.
        tile_size: Tile dimension in pixels (square).
        src_crs: CRS of the source raster.
        window_transform: Affine transform for the tile window.
        window_bounds: Shapely geometry of the tile bounds.
        class_value_field: Field containing class values.
        class_to_id: Mapping from class values to integer IDs.
        coco_annotations: Mutable COCO annotations dict to update in-place.
        ann_id: Current annotation ID counter.
        unclassified_id: Fallback class ID for unmapped features.

    Returns:
        int: Updated annotation ID counter.
    """
    image_id = tile_index
    coco_annotations["images"].append(
        {
            "id": image_id,
            "file_name": f"tile_{tile_index:06d}.tif",
            "width": tile_size,
            "height": tile_size,
            "crs": str(src_crs),
            "transform": str(window_transform),
        }
    )

    for _, feature in window_features.iterrows():
        if class_value_field in feature:
            class_val = feature[class_value_field]
            category_id = class_to_id.get(class_val, unclassified_id)
        else:
            category_id = unclassified_id

        if category_id == 0:
            continue

        geom = feature.geometry.intersection(window_bounds)
        if not geom.is_empty:
            pixel_bounds = _clipped_geom_pixel_bounds(geom, window_transform)
            if pixel_bounds is None:
                continue
            col_min, row_min, col_max, row_max = pixel_bounds

            xmin = max(0, min(tile_size, int(col_min)))
            ymin = max(0, min(tile_size, int(row_min)))
            xmax = max(0, min(tile_size, int(col_max)))
            ymax = max(0, min(tile_size, int(row_max)))

            if xmax - xmin < 1 or ymax - ymin < 1:
                continue

            width = xmax - xmin
            height = ymax - ymin

            ann_id += 1
            coco_annotations["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [xmin, ymin, width, height],
                    "area": width * height,
                    "iscrowd": 0,
                }
            )

    return ann_id


def _create_yolo_annotation(
    window_features,
    tile_index,
    tile_size,
    window_transform,
    window_bounds,
    class_value_field,
    class_to_id,
    label_dir,
    unclassified_id=1,
):
    """Create and save a YOLO-format annotation for a tile.

    Args:
        window_features: GeoDataFrame of features intersecting this tile.
        tile_index: Numeric index for the tile filename.
        tile_size: Tile dimension in pixels (square).
        window_transform: Affine transform for the tile window.
        window_bounds: Shapely geometry of the tile bounds.
        class_value_field: Field containing class values.
        class_to_id: Mapping from class values to integer IDs.
        label_dir: Directory to write YOLO annotation text files.
        unclassified_id: Fallback class ID for unmapped features.
    """
    yolo_annotations = []

    for _, feature in window_features.iterrows():
        if class_value_field in feature:
            class_val = feature[class_value_field]
            resolved_id = class_to_id.get(class_val, unclassified_id)
        else:
            resolved_id = unclassified_id

        if resolved_id == 0:
            continue
        class_id = resolved_id - 1

        geom = feature.geometry.intersection(window_bounds)
        if not geom.is_empty:
            pixel_bounds = _clipped_geom_pixel_bounds(geom, window_transform)
            if pixel_bounds is None:
                continue
            col_min, row_min, col_max, row_max = pixel_bounds

            xmin = max(0, min(tile_size, col_min))
            ymin = max(0, min(tile_size, row_min))
            xmax = max(0, min(tile_size, col_max))
            ymax = max(0, min(tile_size, row_max))

            if xmax - xmin < 1 or ymax - ymin < 1:
                continue

            x_center = ((xmin + xmax) / 2) / tile_size
            y_center = ((ymin + ymax) / 2) / tile_size
            width = (xmax - xmin) / tile_size
            height = (ymax - ymin) / tile_size

            yolo_annotations.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

    if yolo_annotations:
        yolo_path = os.path.join(label_dir, f"tile_{tile_index:06d}.txt")
        with open(yolo_path, "w") as f:
            f.write("\n".join(yolo_annotations))


def _save_tile_geotiff(
    image_data, tile_id, image_dir, tile_size, src_profile, window_transform
):
    """Save an image tile as a GeoTIFF.

    Args:
        image_data: Image array of shape ``(bands, h, w)``.
        tile_id: Numeric tile ID for the filename.
        image_dir: Directory to write the image tile.
        tile_size: Tile dimension in pixels (square).
        src_profile: Rasterio profile from the source raster.
        window_transform: Affine transform for the tile window.

    Returns:
        bool: True if the tile was saved successfully, False otherwise.
    """
    image_path = os.path.join(image_dir, f"tile_{tile_id:06d}.tif")
    profile = src_profile.copy()
    _use_geotiff_driver(profile)
    profile.update(
        {
            "height": tile_size,
            "width": tile_size,
            "count": image_data.shape[0],
            "transform": window_transform,
        }
    )
    try:
        with rasterio.open(image_path, "w", **profile) as dst:
            dst.write(image_data)
        return True
    except Exception as e:
        logger.error(f"ERROR saving image GeoTIFF: {e}")
        return False


def _save_label_geotiff(
    label_mask, tile_id, label_dir, tile_size, src_crs, window_transform
):
    """Save a label mask tile as a GeoTIFF.

    Args:
        label_mask: Label mask array of shape ``(h, w)``.
        tile_id: Numeric tile ID for the filename.
        label_dir: Directory to write the label tile.
        tile_size: Tile dimension in pixels (square).
        src_crs: CRS of the source raster.
        window_transform: Affine transform for the tile window.

    Returns:
        bool: True if the label was saved successfully, False otherwise.
    """
    label_profile = {
        "driver": "GTiff",
        "height": tile_size,
        "width": tile_size,
        "count": 1,
        "dtype": "uint8",
        "crs": src_crs,
        "transform": window_transform,
    }
    label_path = os.path.join(label_dir, f"tile_{tile_id:06d}.tif")
    try:
        with rasterio.open(label_path, "w", **label_profile) as dst:
            dst.write(label_mask.astype(np.uint8), 1)
        return True
    except Exception as e:
        logger.error(f"ERROR saving label GeoTIFF: {e}")
        return False


def _log_export_summary(
    stats,
    out_folder,
    max_tiles,
    image_dir,
    label_dir=None,
    in_class_data=None,
    start_index=0,
):
    """Log an export summary and verify georeference of sample tiles.

    Args:
        stats: Statistics dictionary with keys ``total_tiles``,
            ``tiles_with_features``, ``feature_pixels``, ``errors``.
        out_folder: Path to the output folder.
        max_tiles: Maximum number of tiles processed.
        image_dir: Path to the images directory.
        label_dir: Path to the labels directory (or None).
        in_class_data: Path to the classification data (or None).
        start_index: Starting index used for filenames.
    """
    logger.info("------- Export Summary -------")
    logger.info(f"Total tiles exported: {stats['total_tiles']}")
    if in_class_data is not None:
        logger.info(
            f"Tiles with features: {stats['tiles_with_features']} "
            f"({stats['tiles_with_features'] / max(1, stats['total_tiles']) * 100:.1f}%)"
        )
        if stats["tiles_with_features"] > 0:
            logger.info(
                f"Average feature pixels per tile: "
                f"{stats['feature_pixels'] / stats['tiles_with_features']:.1f}"
            )
    if stats["errors"] > 0:
        logger.info(f"Errors encountered: {stats['errors']}")
    logger.info(f"Output saved to: {out_folder}")

    if stats["total_tiles"] > 0:
        logger.info("------- Georeference Verification -------")
        # Try both naming conventions
        sample_image = os.path.join(image_dir, f"tile_{start_index}.tif")
        if not os.path.exists(sample_image):
            sample_image = os.path.join(image_dir, f"tile_{start_index:06d}.tif")

        if os.path.exists(sample_image):
            try:
                with rasterio.open(sample_image) as img:
                    logger.info(f"Image CRS: {img.crs}")
                    logger.info(f"Image transform: {img.transform}")
                    logger.info(
                        f"Image has georeference: "
                        f"{img.crs is not None and img.transform is not None}"
                    )
                    logger.info(
                        f"Image dimensions: {img.width}x{img.height}, "
                        f"{img.count} bands, {img.dtypes[0]} type"
                    )
            except Exception as e:
                logger.error(f"Error verifying image georeference: {e}")

        if label_dir is not None and in_class_data is not None:
            sample_label = os.path.join(label_dir, f"tile_{start_index}.tif")
            if not os.path.exists(sample_label):
                sample_label = os.path.join(label_dir, f"tile_{start_index:06d}.tif")
            if os.path.exists(sample_label):
                try:
                    with rasterio.open(sample_label) as lbl:
                        logger.info(f"Label CRS: {lbl.crs}")
                        logger.info(f"Label transform: {lbl.transform}")
                        logger.info(
                            f"Label has georeference: "
                            f"{lbl.crs is not None and lbl.transform is not None}"
                        )
                        logger.info(
                            f"Label dimensions: {lbl.width}x{lbl.height}, "
                            f"{lbl.count} bands, {lbl.dtypes[0]} type"
                        )
                except Exception as e:
                    logger.error(f"Error verifying label georeference: {e}")


def export_geotiff_tiles(
    in_raster,
    out_folder,
    in_class_data=None,
    tile_size=256,
    stride=128,
    class_value_field="class",
    buffer_radius=0,
    max_tiles=None,
    quiet=False,
    all_touched=True,
    create_overview=False,
    skip_empty_tiles=False,
    metadata_format="PASCAL_VOC",
    apply_augmentation=False,
    augmentation_count=3,
    augmentation_transforms=None,
    tiling_strategy="grid",
    class_to_id=None,
    remap_classes=True,
    unclassified_id=None,
):
    """
    Export georeferenced GeoTIFF tiles and labels from raster and classification data.

    Args:
        in_raster (str): Path to input raster image
        out_folder (str): Path to output folder
        in_class_data (str, optional): Path to classification data - can be vector file or raster.
            If None, only image tiles will be exported without labels. Defaults to None.
        tile_size (int): Size of tiles in pixels (square)
        stride (int): Step size between tiles
        class_value_field (str): Field containing class values (for vector data)
        buffer_radius (float): Buffer to add around features (in units of the CRS)
        max_tiles (int): Maximum number of tiles to process (None for all)
        quiet (bool): If True, suppress non-essential output
        all_touched (bool): Whether to use all_touched=True in rasterization (for vector data)
        create_overview (bool): Whether to create an overview image of all tiles
        skip_empty_tiles (bool): If True, skip tiles with no features
        metadata_format (str): Output metadata format (PASCAL_VOC, COCO, YOLO). Default: PASCAL_VOC
        apply_augmentation (bool): If True, generate augmented versions of each tile.
            This will create multiple variants of each tile using data augmentation techniques.
            Defaults to False.
        augmentation_count (int): Number of augmented versions to generate per tile
            (only used if apply_augmentation=True). Defaults to 3.
        augmentation_transforms (albumentations.Compose, optional): Custom augmentation transforms.
            If None and apply_augmentation=True, uses default transforms from
            get_default_augmentation_transforms(). Should be an albumentations.Compose object.
            Defaults to None.
        tiling_strategy (str, optional): Tiling strategy to use. Options are:
            - "grid": Regular grid tiling with specified stride (default behavior)
            - "flipnslide": Flip-n-Slide augmentation strategy with overlapping tiles
            Defaults to "grid".
        class_to_id (dict, optional): Explicit mapping from original class values
            to output integer class IDs in ``[0, 255]`` (``0`` represents
            background). Use this to enforce a fixed project-wide class schema
            across separate exports even when some classes are absent from a
            given scene. Takes precedence over ``remap_classes``. Defaults to None.
        remap_classes (bool, optional): If True (default), remap discovered
            unique class values to consecutive 1-based integers (``1..N``).
            If False, preserve original integer class values (must be in
            ``[0, 255]``) so missing classes do not shift remaining class IDs.
            Ignored when ``class_to_id`` is provided. Defaults to True.

    Returns:
        None: Tiles and labels are saved to out_folder.

    Example:
        >>> # Export tiles without augmentation
        >>> export_geotiff_tiles('image.tif', 'output/', 'labels.tif')
        >>>
        >>> # Export tiles with default augmentation (3 augmented versions per tile)
        >>> export_geotiff_tiles('image.tif', 'output/', 'labels.tif',
        ...                      apply_augmentation=True)
        >>>
        >>> # Export with custom augmentation
        >>> import albumentations as A
        >>> custom_transform = A.Compose([
        ...     A.HorizontalFlip(p=0.5),
        ...     A.RandomBrightnessContrast(p=0.5),
        ... ])
        >>> export_geotiff_tiles('image.tif', 'output/', 'labels.tif',
        ...                      apply_augmentation=True,
        ...                      augmentation_count=5,
        ...                      augmentation_transforms=custom_transform)
        >>>
        >>> # Export with Flip-n-Slide tiling strategy
        >>> export_geotiff_tiles('image.tif', 'output/', 'labels.tif',
        ...                      tiling_strategy='flipnslide')
    """

    logging.getLogger("rasterio").setLevel(logging.ERROR)

    if apply_augmentation and augmentation_count < 0:
        raise ValueError(
            f"augmentation_count must be >= 0 when apply_augmentation is True, got {augmentation_count}"
        )

    validated_class_to_id = (
        _validate_class_to_id(class_to_id) if class_to_id is not None else None
    )
    validated_unclassified_id = (
        _validate_unclassified_id(unclassified_id)
        if unclassified_id is not None
        else None
    )

    # Handle FlipnSlide tiling strategy
    if tiling_strategy == "flipnslide":
        if apply_augmentation:
            warnings.warn(
                "apply_augmentation is ignored when using tiling_strategy='flipnslide'. "
                "FlipnSlide applies its own augmentation scheme."
            )
        if stride != 128:
            warnings.warn(
                "stride parameter is ignored when using tiling_strategy='flipnslide'. "
                "FlipnSlide uses its own stride pattern (tile_size/2)."
            )
        if (
            validated_class_to_id is not None
            or not remap_classes
            or validated_unclassified_id is not None
        ):
            raise ValueError(
                "class_to_id, remap_classes=False, and unclassified_id are not "
                "supported with tiling_strategy='flipnslide'. Use "
                "tiling_strategy='grid' for explicit or preserved class ID mappings."
            )

        # Use the dedicated FlipnSlide export function
        stats = export_flipnslide_tiles(
            in_raster=in_raster,
            out_folder=out_folder,
            in_class_data=in_class_data,
            tile_size=tile_size,
            quiet=quiet,
        )

        if not quiet:
            logger.info("Used Flip-n-Slide tiling strategy")
            logger.info(
                f"Generated {stats['total_tiles']} tiles with spatial context preservation"
            )

        return
    elif tiling_strategy != "grid":
        raise ValueError(
            f"Unknown tiling_strategy '{tiling_strategy}'. Must be 'grid' or 'flipnslide'."
        )

    # Initialize augmentation transforms if needed
    if apply_augmentation:
        if augmentation_transforms is None:
            augmentation_transforms = get_default_augmentation_transforms(
                tile_size=tile_size
            )
        if not quiet:
            logger.info(
                f"Data augmentation enabled: generating {augmentation_count} augmented versions per tile"
            )

    # Create output directories
    os.makedirs(out_folder, exist_ok=True)
    image_dir = os.path.join(out_folder, "images")
    os.makedirs(image_dir, exist_ok=True)

    # Only create label and annotation directories if class data is provided
    if in_class_data is not None:
        label_dir = os.path.join(out_folder, "labels")
        os.makedirs(label_dir, exist_ok=True)

        # Create annotation directory based on metadata format
        if metadata_format in ["PASCAL_VOC", "COCO"]:
            ann_dir = os.path.join(out_folder, "annotations")
            os.makedirs(ann_dir, exist_ok=True)

        # Initialize COCO annotations dictionary
        if metadata_format == "COCO":
            coco_annotations = {"images": [], "annotations": [], "categories": []}
            ann_id = 0

    # Determine if class data is raster or vector (only if class data provided)
    is_class_data_raster = _detect_class_data_type(in_class_data, quiet=quiet)

    # Open the input raster (and keep class raster open across tiles if raster)
    with contextlib.ExitStack() as stack:
        src = stack.enter_context(rasterio.open(in_raster))
        class_src = (
            stack.enter_context(rasterio.open(in_class_data))
            if (in_class_data is not None and is_class_data_raster)
            else None
        )
        if not quiet:
            logger.info(f"Raster info for {in_raster}:")
            logger.info(f"  CRS: {src.crs}")
            logger.info(f"  Dimensions: {src.width} x {src.height}")
            logger.info(f"  Resolution: {src.res}")
            logger.info(f"  Bands: {src.count}")
            logger.info(f"  Bounds: {src.bounds}")

        # Calculate number of tiles (always >= 1 even when raster is smaller than tile_size)
        num_tiles_x = (
            1
            if src.width <= tile_size
            else math.ceil((src.width - tile_size) / stride) + 1
        )
        num_tiles_y = (
            1
            if src.height <= tile_size
            else math.ceil((src.height - tile_size) / stride) + 1
        )
        total_tiles = num_tiles_x * num_tiles_y

        if max_tiles is None:
            max_tiles = total_tiles

        # Process classification data (only if class data provided)
        resolved_class_to_id = {}
        if validated_unclassified_id is not None:
            resolved_unclassified_id = validated_unclassified_id
        else:
            resolved_unclassified_id = 0 if validated_class_to_id is not None else 1
        gdf = None

        if in_class_data is not None and is_class_data_raster:
            resolved_class_to_id, coco_categories = _load_class_data_raster(
                in_class_data,
                src.crs,
                quiet=quiet,
                metadata_format=metadata_format,
                remap_classes=remap_classes,
                class_to_id=validated_class_to_id,
            )
            if metadata_format == "COCO":
                coco_annotations["categories"].extend(coco_categories)

        elif in_class_data is not None:
            gdf, resolved_class_to_id, coco_categories = _load_class_data_vector(
                in_class_data,
                src.crs,
                class_value_field=class_value_field,
                buffer_radius=buffer_radius,
                quiet=quiet,
                metadata_format=metadata_format,
                remap_classes=remap_classes,
                class_to_id=validated_class_to_id,
            )
            if validated_unclassified_id is not None and resolved_unclassified_id > 0:
                resolved_class_to_id = _ensure_unclassified_entry(
                    resolved_class_to_id, resolved_unclassified_id
                )
                if metadata_format == "COCO":
                    coco_categories = _build_coco_categories(resolved_class_to_id)
            if metadata_format == "COCO":
                coco_annotations["categories"].extend(coco_categories)

        # Create progress bar
        pbar = tqdm(
            total=min(total_tiles, max_tiles),
            desc="Generating tiles",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            disable=quiet,
        )

        # Track statistics for summary
        stats = {
            "total_tiles": 0,
            "tiles_with_features": 0,
            "feature_pixels": 0,
            "errors": 0,
            "tile_coordinates": [],  # For overview image
            "class_to_id": dict(resolved_class_to_id),
            "unclassified_id": (
                int(resolved_unclassified_id) if in_class_data is not None else None
            ),
        }

        # Process tiles
        tile_index = 0
        for y in range(num_tiles_y):
            for x in range(num_tiles_x):
                if tile_index >= max_tiles:
                    break

                # Compute tile window and bounds
                window, window_transform, window_bounds, minx, miny, maxx, maxy = (
                    _compute_tile_window(
                        x, y, stride, stride, tile_size, tile_size, src
                    )
                )

                # Store tile coordinates for overview
                if create_overview:
                    window_x = x * stride
                    window_y = y * stride
                    if window_x + tile_size > src.width:
                        window_x = max(0, src.width - tile_size)
                    if window_y + tile_size > src.height:
                        window_y = max(0, src.height - tile_size)
                    stats["tile_coordinates"].append(
                        {
                            "index": tile_index,
                            "x": window_x,
                            "y": window_y,
                            "bounds": [minx, miny, maxx, maxy],
                            "has_features": False,
                        }
                    )

                # Create label mask
                label_mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
                has_features = False
                window_features = None

                # Process classification data to create labels
                if in_class_data is not None and is_class_data_raster:
                    try:
                        label_mask, has_features = _rasterize_label_from_raster(
                            class_src if class_src is not None else in_class_data,
                            minx,
                            miny,
                            maxx,
                            maxy,
                            tile_size,
                            resolved_class_to_id,
                            window=window,
                            image_transform=src.transform,
                            window_transform=window_transform,
                            image_crs=src.crs,
                        )
                        if (
                            has_features
                            and create_overview
                            and tile_index < len(stats["tile_coordinates"])
                        ):
                            stats["tile_coordinates"][tile_index]["has_features"] = True
                    except Exception as e:
                        pbar.write(f"Error reading class raster window: {e}")
                        stats["errors"] += 1

                elif in_class_data is not None and gdf is not None:
                    label_mask, has_features, window_features, errs = (
                        _rasterize_label_from_vector(
                            gdf,
                            window_bounds,
                            window_transform,
                            tile_size,
                            class_value_field,
                            resolved_class_to_id,
                            all_touched=all_touched,
                            unclassified_id=resolved_unclassified_id,
                        )
                    )
                    stats["errors"] += errs
                    if (
                        has_features
                        and create_overview
                        and tile_index < len(stats["tile_coordinates"])
                    ):
                        stats["tile_coordinates"][tile_index]["has_features"] = True

                # Skip tile if no features and skip_empty_tiles is True (only when class data provided)
                if in_class_data is not None and skip_empty_tiles and not has_features:
                    pbar.update(1)
                    tile_index += 1
                    continue

                # Pad only when the window hangs off the raster. boundless=True
                # resamples an in-range window of a rotated raster.
                image_data = _read_tile_array(src, window)

                # Helper function to save a single tile (original or augmented)
                def save_tile(
                    img_data,
                    lbl_mask,
                    tile_id,
                    img_profile,
                    window_trans,
                    is_augmented=False,
                ):
                    """Save a single image and label tile."""
                    # Export image as GeoTIFF
                    image_path = os.path.join(image_dir, f"tile_{tile_id:06d}.tif")

                    # Update profile
                    img_profile_copy = img_profile.copy()
                    _use_geotiff_driver(img_profile_copy)
                    img_profile_copy.update(
                        {
                            "height": tile_size,
                            "width": tile_size,
                            "count": img_data.shape[0],
                            "transform": window_trans,
                        }
                    )

                    # Save image as GeoTIFF
                    try:
                        with rasterio.open(image_path, "w", **img_profile_copy) as dst:
                            dst.write(img_data)
                        stats["total_tiles"] += 1
                    except Exception as e:
                        pbar.write(f"ERROR saving image GeoTIFF: {e}")
                        stats["errors"] += 1
                        return

                    # Export label as GeoTIFF (only if class data provided)
                    if in_class_data is not None:
                        # Create profile for label GeoTIFF
                        label_profile = {
                            "driver": "GTiff",
                            "height": tile_size,
                            "width": tile_size,
                            "count": 1,
                            "dtype": "uint8",
                            "crs": src.crs,
                            "transform": window_trans,
                        }

                        label_path = os.path.join(label_dir, f"tile_{tile_id:06d}.tif")
                        try:
                            with rasterio.open(label_path, "w", **label_profile) as dst:
                                dst.write(lbl_mask.astype(np.uint8), 1)

                            if not is_augmented and np.any(lbl_mask > 0):
                                stats["tiles_with_features"] += 1
                                stats["feature_pixels"] += np.count_nonzero(lbl_mask)
                        except Exception as e:
                            pbar.write(f"ERROR saving label GeoTIFF: {e}")
                            stats["errors"] += 1

                # Compute collision-free tile ID when augmentation is enabled
                orig_tile_id = (
                    tile_index * (augmentation_count + 1)
                    if apply_augmentation
                    else tile_index
                )

                # Save original tile
                save_tile(
                    image_data,
                    label_mask,
                    orig_tile_id,
                    src.profile,
                    window_transform,
                    is_augmented=False,
                )

                # Generate and save augmented tiles if enabled
                if apply_augmentation:
                    orig_dtype = image_data.dtype
                    for aug_idx in range(augmentation_count):
                        # Prepare image for augmentation (convert from CHW to HWC)
                        img_for_aug = np.transpose(image_data, (1, 2, 0))
                        rescaled_range = None

                        # Scale non-uint8 data to [0, 255] uint8 without modulo
                        # wraparound, remembering the range to restore original
                        # value scale and dtype after augmentation.
                        if not np.issubdtype(orig_dtype, np.uint8):
                            img_float = img_for_aug.astype(np.float64)
                            finite_mask = np.isfinite(img_float)
                            if np.any(finite_mask):
                                lo = float(img_float[finite_mask].min())
                                hi = float(img_float[finite_mask].max())
                            else:
                                lo, hi = 0.0, 0.0

                            if (
                                np.issubdtype(orig_dtype, np.floating)
                                and lo >= 0.0
                                and hi <= 1.0
                            ):
                                rescaled_range = (0.0, 1.0)
                                img_for_aug = np.clip(
                                    np.rint(np.nan_to_num(img_float, nan=0.0) * 255.0),
                                    0,
                                    255,
                                ).astype(np.uint8)
                            elif hi > lo:
                                rescaled_range = (lo, hi)
                                scaled = (
                                    (np.nan_to_num(img_float, nan=lo) - lo)
                                    / (hi - lo)
                                    * 255.0
                                )
                                img_for_aug = np.clip(np.rint(scaled), 0, 255).astype(
                                    np.uint8
                                )
                            else:
                                rescaled_range = (lo, lo)
                                img_for_aug = np.zeros(
                                    img_for_aug.shape, dtype=np.uint8
                                )

                        # Apply augmentation
                        try:
                            if in_class_data is not None:
                                # Augment both image and mask
                                augmented = augmentation_transforms(
                                    image=img_for_aug, mask=label_mask
                                )
                                aug_image = augmented["image"]
                                aug_mask = augmented["mask"]
                            else:
                                # Augment only image
                                augmented = augmentation_transforms(image=img_for_aug)
                                aug_image = augmented["image"]
                                aug_mask = label_mask

                            # Convert back from HWC to CHW
                            aug_image = np.transpose(aug_image, (2, 0, 1))

                            # Restore original value scale and dtype
                            if rescaled_range is not None:
                                lo, hi = rescaled_range
                                if hi > lo:
                                    if aug_image.dtype == np.uint8:
                                        restored = (
                                            aug_image.astype(np.float64)
                                            / 255.0
                                            * (hi - lo)
                                            + lo
                                        )
                                    else:
                                        restored = aug_image.astype(np.float64)
                                else:
                                    restored = np.full(
                                        aug_image.shape, lo, dtype=np.float64
                                    )

                                if np.issubdtype(orig_dtype, np.integer):
                                    info = np.iinfo(orig_dtype)
                                    aug_image = np.clip(
                                        np.rint(restored), info.min, info.max
                                    ).astype(orig_dtype)
                                else:
                                    aug_image = restored.astype(orig_dtype)
                            else:
                                aug_image = aug_image.astype(orig_dtype)

                            # Generate unique tile ID for augmented version
                            aug_tile_id = orig_tile_id + aug_idx + 1

                            # Save augmented tile
                            save_tile(
                                aug_image,
                                aug_mask,
                                aug_tile_id,
                                src.profile,
                                window_transform,
                                is_augmented=True,
                            )

                        except Exception as e:
                            pbar.write(
                                f"ERROR applying augmentation {aug_idx} to tile {tile_index}: {e}"
                            )
                            stats["errors"] += 1

                # Create annotations for object detection if using vector class data
                if (
                    in_class_data is not None
                    and not is_class_data_raster
                    and gdf is not None
                    and window_features is not None
                    and len(window_features) > 0
                ):
                    if metadata_format == "PASCAL_VOC":
                        _create_pascal_voc_annotation(
                            window_features,
                            orig_tile_id,
                            tile_size,
                            image_data,
                            src.crs,
                            window_transform,
                            window_bounds,
                            class_value_field,
                            ann_dir,
                            minx,
                            miny,
                            maxx,
                            maxy,
                            class_to_id=resolved_class_to_id,
                            unclassified_id=resolved_unclassified_id,
                        )

                    elif metadata_format == "COCO":
                        ann_id = _create_coco_annotation(
                            window_features,
                            orig_tile_id,
                            tile_size,
                            src.crs,
                            window_transform,
                            window_bounds,
                            class_value_field,
                            resolved_class_to_id,
                            coco_annotations,
                            ann_id,
                            unclassified_id=resolved_unclassified_id,
                        )

                    elif metadata_format == "YOLO":
                        _create_yolo_annotation(
                            window_features,
                            orig_tile_id,
                            tile_size,
                            window_transform,
                            window_bounds,
                            class_value_field,
                            resolved_class_to_id,
                            label_dir,
                            unclassified_id=resolved_unclassified_id,
                        )

                # Update progress bar. refresh=False lets tqdm throttle the
                # redraws; otherwise every tile forces a redraw, which floods
                # notebook front ends (e.g., Colab) and can freeze the tab.
                pbar.set_description(
                    f"Generated: {stats['total_tiles']}, With features: {stats['tiles_with_features']}",
                    refresh=False,
                )
                pbar.update(1)

                tile_index += 1
                if tile_index >= max_tiles:
                    break

            if tile_index >= max_tiles:
                break

        # Close progress bar
        pbar.close()

        # Save COCO annotations if applicable (only if class data provided)
        if in_class_data is not None and metadata_format == "COCO":
            try:
                with open(os.path.join(ann_dir, "instances.json"), "w") as f:
                    json.dump(coco_annotations, f, indent=2)
                if not quiet:
                    logger.info(
                        f"Saved COCO annotations: {len(coco_annotations['images'])} images, "
                        f"{len(coco_annotations['annotations'])} annotations, "
                        f"{len(coco_annotations['categories'])} categories"
                    )
            except Exception as e:
                if not quiet:
                    logger.error(f"ERROR saving COCO annotations: {e}")
                stats["errors"] += 1

        # Save YOLO classes file if applicable (only if class data provided)
        if in_class_data is not None and metadata_format == "YOLO":
            try:
                # Create classes.txt with class names aligned to 0-based IDs
                classes_path = os.path.join(out_folder, "classes.txt")
                yolo_class_names = _build_yolo_class_names(resolved_class_to_id)
                with open(classes_path, "w") as f:
                    for class_name in yolo_class_names:
                        f.write(f"{class_name}\n")
                if not quiet:
                    logger.info(
                        f"Saved YOLO classes file with {len(yolo_class_names)} classes"
                    )
            except Exception as e:
                if not quiet:
                    logger.error(f"ERROR saving YOLO classes file: {e}")
                stats["errors"] += 1

        # Create overview image if requested
        if create_overview and stats["tile_coordinates"]:
            try:
                from geoai.utils import create_overview_image

                create_overview_image(
                    src,
                    stats["tile_coordinates"],
                    os.path.join(out_folder, "overview.png"),
                    tile_size,
                    stride,
                    in_class_data=in_class_data,
                )
            except Exception as e:
                logger.warning(f"Failed to create overview image: {e}")

        # Report results
        if not quiet:
            _log_export_summary(
                stats,
                out_folder,
                max_tiles,
                image_dir,
                label_dir=label_dir if in_class_data is not None else None,
                in_class_data=in_class_data,
                start_index=0,
            )

        # Return statistics dictionary for further processing if needed
        return stats


def export_geotiff_tiles_batch(
    images_folder,
    masks_folder=None,
    masks_file=None,
    output_folder=None,
    tile_size=256,
    stride=128,
    class_value_field="class",
    buffer_radius=0,
    max_tiles=None,
    quiet=False,
    all_touched=True,
    skip_empty_tiles=False,
    image_extensions=None,
    mask_extensions=None,
    match_by_name=False,
    metadata_format="PASCAL_VOC",
    class_to_id=None,
    remap_classes=True,
    unclassified_id=None,
) -> Dict[str, Any]:
    """
    Export georeferenced GeoTIFF tiles from images and optionally masks.

    This function supports four modes:
    1. Images only (no masks) - when neither masks_file nor masks_folder is provided
    2. Single vector file covering all images (masks_file parameter)
    3. Multiple vector files, one per image (masks_folder parameter)
    4. Multiple raster mask files (masks_folder parameter)

    For mode 1 (images only), only image tiles will be exported without labels.

    For mode 2 (single vector file), specify masks_file path. The function will
    use spatial intersection to determine which features apply to each image.

    For mode 3/4 (multiple mask files), specify masks_folder path. Images and masks
    are paired either by matching filenames (match_by_name=True) or by sorted order
    (match_by_name=False).

    All image tiles are saved to a single 'images' folder and all mask tiles (if provided)
    to a single 'masks' folder within the output directory.

    Class values are collected from every mask up front and sorted, so a single
    class-to-ID mapping is shared by all mask tiles and annotations. A class that
    is absent from one mask still keeps the same pixel value and category ID in
    the masks where it does appear. To keep class IDs identical across separate
    batch calls (e.g., different years or train/val splits where a class may be
    completely absent from one batch), pass an explicit ``class_to_id`` mapping
    or set ``remap_classes=False`` to preserve original integer class values.

    Args:
        images_folder (str): Path to folder containing raster images
        masks_folder (str, optional): Path to folder containing classification masks/vectors.
            Use this for multiple mask files (one per image or raster masks). If not provided
            and masks_file is also not provided, only image tiles will be exported.
        masks_file (str, optional): Path to a single vector file covering all images.
            Use this for a single GeoJSON/Shapefile that covers multiple images. If not provided
            and masks_folder is also not provided, only image tiles will be exported.
        output_folder (str, optional): Path to output folder. If None, creates 'tiles'
            subfolder in images_folder.
        tile_size (int): Size of tiles in pixels (square)
        stride (int): Step size between tiles
        class_value_field (str): Field containing class values (for vector data)
        buffer_radius (float): Buffer to add around features (in units of the CRS)
        max_tiles (int): Maximum number of tiles to process per image (None for all)
        quiet (bool): If True, suppress non-essential output
        all_touched (bool): Whether to use all_touched=True in rasterization (for vector data)
        create_overview (bool): Whether to create an overview image of all tiles
        skip_empty_tiles (bool): If True, skip tiles with no features
        image_extensions (list): List of image file extensions to process (default: common raster formats)
        mask_extensions (list): List of mask file extensions to process (default: common raster/vector formats)
        match_by_name (bool): If True, match image and mask files by base filename.
            If False, match by sorted order (alphabetically). Only applies when masks_folder is used.
        metadata_format (str): Annotation format - "PASCAL_VOC" (XML), "COCO" (JSON), or "YOLO" (TXT).
            Default is "PASCAL_VOC".
        class_to_id (dict, optional): Explicit mapping from original class values
            to output integer class IDs in ``[0, 255]`` (``0`` represents
            background). When provided, skips class scanning and applies this
            exact mapping across all masks and annotations. Takes precedence
            over ``remap_classes``. Defaults to None.
        remap_classes (bool, optional): If True (default), remap discovered
            unique class values to consecutive 1-based integers (``1..N``).
            If False, preserve original integer class values (must be in
            ``[0, 255]``) so missing classes do not renumber remaining classes.
            Ignored when ``class_to_id`` is provided. Defaults to True.
        unclassified_id (int, optional): Fallback class ID in ``[0, 255]`` for
            vector features whose class is missing or not present in an explicit
            ``class_to_id`` mapping (for example, reusing ``stats["unclassified_id"]``
            alongside ``stats["class_to_id"]`` from a previous batch). Defaults
            to ``0`` (background) when ``class_to_id`` is explicitly provided.

    Returns:
        Dict[str, Any]: Dictionary containing batch processing statistics

    Raises:
        ValueError: If no images found, or if masks_folder and masks_file are both specified,
            or if counts don't match when using masks_folder with match_by_name=False.

    Examples:
        # Images only (no masks)
        >>> stats = export_geotiff_tiles_batch(
        ...     images_folder='data/images',
        ...     output_folder='output/tiles'
        ... )

        # Single vector file covering all images
        >>> stats = export_geotiff_tiles_batch(
        ...     images_folder='data/images',
        ...     masks_file='data/buildings.geojson',
        ...     output_folder='output/tiles'
        ... )

        # Multiple vector files, matched by filename
        >>> stats = export_geotiff_tiles_batch(
        ...     images_folder='data/images',
        ...     masks_folder='data/masks',
        ...     output_folder='output/tiles',
        ...     match_by_name=True
        ... )

        # Multiple mask files, matched by sorted order
        >>> stats = export_geotiff_tiles_batch(
        ...     images_folder='data/images',
        ...     masks_folder='data/masks',
        ...     output_folder='output/tiles',
        ...     match_by_name=False
        ... )
    """

    logging.getLogger("rasterio").setLevel(logging.ERROR)

    # Validate input parameters
    if masks_folder is not None and masks_file is not None:
        raise ValueError(
            "Cannot specify both masks_folder and masks_file. Please use only one."
        )

    validated_class_to_id = (
        _validate_class_to_id(class_to_id) if class_to_id is not None else None
    )
    validated_unclassified_id = (
        _validate_unclassified_id(unclassified_id)
        if unclassified_id is not None
        else None
    )

    # Default output folder if not specified
    if output_folder is None:
        output_folder = os.path.join(images_folder, "tiles")

    # Default extensions if not provided
    if image_extensions is None:
        image_extensions = [".tif", ".tiff", ".jpg", ".jpeg", ".png", ".jp2", ".img"]
    if mask_extensions is None:
        mask_extensions = [
            ".tif",
            ".tiff",
            ".jpg",
            ".jpeg",
            ".png",
            ".jp2",
            ".img",
            ".shp",
            ".geojson",
            ".gpkg",
            ".geoparquet",
            ".json",
        ]

    # Convert extensions to lowercase for comparison
    image_extensions = [ext.lower() for ext in image_extensions]
    mask_extensions = [ext.lower() for ext in mask_extensions]

    # Create output folder structure
    os.makedirs(output_folder, exist_ok=True)
    output_images_dir = os.path.join(output_folder, "images")
    os.makedirs(output_images_dir, exist_ok=True)

    # Only create masks directory if masks are provided
    output_masks_dir = None
    if masks_folder is not None or masks_file is not None:
        output_masks_dir = os.path.join(output_folder, "masks")
        os.makedirs(output_masks_dir, exist_ok=True)

    # Create annotation directory based on metadata format (only if masks are provided)
    ann_dir = None
    if (masks_folder is not None or masks_file is not None) and metadata_format in [
        "PASCAL_VOC",
        "COCO",
    ]:
        ann_dir = os.path.join(output_folder, "annotations")
        os.makedirs(ann_dir, exist_ok=True)

    # Initialize COCO annotations dictionary (only if masks are provided)
    coco_annotations = None
    if (
        masks_folder is not None or masks_file is not None
    ) and metadata_format == "COCO":
        coco_annotations = {"images": [], "annotations": [], "categories": []}

    # Initialize YOLO class set (only if masks are provided)
    yolo_classes = (
        set()
        if (masks_folder is not None or masks_file is not None)
        and metadata_format == "YOLO"
        else None
    )

    # Get list of image files
    image_files = []
    for ext in image_extensions:
        pattern = os.path.join(images_folder, f"*{ext}")
        image_files.extend(glob.glob(pattern))

    # Sort files for consistent processing
    image_files.sort()

    if not image_files:
        raise ValueError(
            f"No image files found in {images_folder} with extensions {image_extensions}"
        )

    # Handle different mask input modes
    use_single_mask_file = masks_file is not None
    has_masks = masks_file is not None or masks_folder is not None
    mask_files = []
    image_mask_pairs = []

    if not has_masks:
        # Mode 0: No masks - create pairs with None for mask
        for image_file in image_files:
            image_mask_pairs.append((image_file, None, None))

    elif use_single_mask_file:
        # Mode 1: Single vector file covering all images
        if not os.path.exists(masks_file):
            raise ValueError(f"Mask file not found: {masks_file}")

        # Load the single mask file once - will be spatially filtered per image
        single_mask_gdf = _read_vector_data(masks_file)

        if not quiet:
            logger.info(f"Using single mask file: {masks_file}")
            logger.info(
                f"Mask contains {len(single_mask_gdf)} features in CRS: {single_mask_gdf.crs}"
            )

        # Create pairs with the same mask file for all images
        for image_file in image_files:
            image_mask_pairs.append((image_file, masks_file, single_mask_gdf))

    else:
        # Mode 2/3: Multiple mask files (vector or raster)
        # Get list of mask files
        for ext in mask_extensions:
            pattern = os.path.join(masks_folder, f"*{ext}")
            mask_files.extend(glob.glob(pattern))

        # Sort files for consistent processing
        mask_files.sort()

        if not mask_files:
            raise ValueError(
                f"No mask files found in {masks_folder} with extensions {mask_extensions}"
            )

        # Match images to masks
        if match_by_name:
            # Match by base filename
            image_dict = {
                os.path.splitext(os.path.basename(f))[0]: f for f in image_files
            }
            mask_dict = {
                os.path.splitext(os.path.basename(f))[0]: f for f in mask_files
            }

            # Find matching pairs
            for img_base, img_path in image_dict.items():
                if img_base in mask_dict:
                    image_mask_pairs.append((img_path, mask_dict[img_base], None))
                else:
                    if not quiet:
                        logger.warning(f"No mask found for image {img_base}")

            if not image_mask_pairs:
                # Provide detailed error message with found files
                image_bases = list(image_dict.keys())
                mask_bases = list(mask_dict.keys())
                error_msg = (
                    "No matching image-mask pairs found when matching by filename. "
                    "Check that image and mask files have matching base names.\n"
                    f"Found {len(image_bases)} image(s): "
                    f"{', '.join(image_bases[:5]) if image_bases else 'None found'}"
                    f"{'...' if len(image_bases) > 5 else ''}\n"
                    f"Found {len(mask_bases)} mask(s): "
                    f"{', '.join(mask_bases[:5]) if mask_bases else 'None found'}"
                    f"{'...' if len(mask_bases) > 5 else ''}\n"
                    "Tip: Set match_by_name=False to match by sorted order, or ensure filenames match."
                )
                raise ValueError(error_msg)

        else:
            # Match by sorted order
            if len(image_files) != len(mask_files):
                raise ValueError(
                    f"Number of image files ({len(image_files)}) does not match "
                    f"number of mask files ({len(mask_files)}) when matching by sorted order. "
                    f"Use match_by_name=True for filename-based matching."
                )

            # Create pairs by sorted order
            for image_file, mask_file in zip(image_files, mask_files):
                image_mask_pairs.append((image_file, mask_file, None))

    # Build one class-to-ID mapping for the whole batch so that mask pixel
    # values and annotation category IDs stay consistent across every pair,
    # even when an individual mask is missing some of the classes.
    batch_class_to_id = None
    batch_unclassified_id = 1
    if has_masks:
        if validated_class_to_id is not None:
            batch_unclassified_id = (
                validated_unclassified_id
                if validated_unclassified_id is not None
                else 0
            )
            batch_class_to_id = _ensure_unclassified_entry(
                validated_class_to_id, batch_unclassified_id
            )
            if not quiet:
                logger.info(f"Using provided class_to_id mapping: {batch_class_to_id}")
        else:
            scan_files = (
                [masks_file]
                if use_single_mask_file
                else sorted(
                    {pair[1] for pair in image_mask_pairs if pair[1] is not None}
                )
            )
            batch_class_to_id, batch_unclassified_id = _collect_batch_class_mapping(
                scan_files,
                class_value_field=class_value_field,
                quiet=quiet,
                preloaded=(
                    {masks_file: single_mask_gdf} if use_single_mask_file else None
                ),
                remap_classes=remap_classes,
                unclassified_id=validated_unclassified_id,
            )

        # Seed the aggregated annotation classes from the batch mapping so that
        # every class is present even if it never appears in an exported tile.
        if metadata_format == "COCO":
            coco_annotations["categories"] = _build_coco_categories(batch_class_to_id)
        elif metadata_format == "YOLO":
            yolo_classes.update(
                cls for cls, cid in batch_class_to_id.items() if int(cid) > 0
            )

    # Initialize batch statistics
    batch_stats = {
        "total_image_pairs": 0,
        "processed_pairs": 0,
        "total_tiles": 0,
        "tiles_with_features": 0,
        "errors": 0,
        "processed_files": [],
        "failed_files": [],
        "class_to_id": dict(batch_class_to_id) if batch_class_to_id else {},
        "unclassified_id": int(batch_unclassified_id) if has_masks else None,
    }

    if not quiet:
        if not has_masks:
            logger.info(
                f"Found {len(image_files)} image files to process (images only, no masks)"
            )
        elif use_single_mask_file:
            logger.info(f"Found {len(image_files)} image files to process")
            logger.info(f"Using single mask file: {masks_file}")
        else:
            logger.info(
                f"Found {len(image_mask_pairs)} matching image-mask pairs to process"
            )
            logger.info(f"Processing batch from {images_folder} and {masks_folder}")
        logger.info(f"Output folder: {output_folder}")
        logger.info("-" * 60)

    # Global counters for unique tile naming and COCO annotation IDs (1-based)
    global_tile_counter = 0
    global_coco_ann_id = 1

    # Process each image-mask pair
    for idx, (image_file, mask_file, mask_gdf) in enumerate(
        tqdm(
            image_mask_pairs,
            desc="Processing image pairs",
            disable=quiet,
        )
    ):
        batch_stats["total_image_pairs"] += 1

        # Get base filename without extension for naming (use image filename)
        base_name = os.path.splitext(os.path.basename(image_file))[0]

        try:
            if not quiet:
                logger.info(f"Processing: {base_name}")
                logger.info(f"  Image: {os.path.basename(image_file)}")
                if mask_file is not None:
                    if use_single_mask_file:
                        logger.info(
                            f"  Mask: {os.path.basename(mask_file)} (spatially filtered)"
                        )
                    else:
                        logger.info(f"  Mask: {os.path.basename(mask_file)}")
                else:
                    logger.info(f"  Mask: None (images only)")

            # Process the image-mask pair
            tiles_generated = _process_image_mask_pair(
                image_file=image_file,
                mask_file=mask_file,
                base_name=base_name,
                output_images_dir=output_images_dir,
                output_masks_dir=output_masks_dir,
                global_tile_counter=global_tile_counter,
                tile_size=tile_size,
                stride=stride,
                class_value_field=class_value_field,
                buffer_radius=buffer_radius,
                max_tiles=max_tiles,
                all_touched=all_touched,
                skip_empty_tiles=skip_empty_tiles,
                quiet=quiet,
                mask_gdf=mask_gdf,  # Pass pre-loaded GeoDataFrame if using single mask
                use_single_mask_file=use_single_mask_file,
                class_to_id=batch_class_to_id,
                unclassified_id=batch_unclassified_id,
                remap_classes=remap_classes,
                metadata_format=metadata_format,
                ann_dir=(
                    ann_dir
                    if "ann_dir" in locals()
                    and metadata_format in ["PASCAL_VOC", "COCO"]
                    else None
                ),
                coco_ann_id_start=global_coco_ann_id,
            )

            # Update counters
            global_tile_counter += tiles_generated["total_tiles"]
            if "next_coco_ann_id" in tiles_generated:
                global_coco_ann_id = tiles_generated["next_coco_ann_id"]

            # Update batch statistics
            batch_stats["processed_pairs"] += 1
            batch_stats["total_tiles"] += tiles_generated["total_tiles"]
            batch_stats["tiles_with_features"] += tiles_generated["tiles_with_features"]
            batch_stats["errors"] += tiles_generated["errors"]

            batch_stats["processed_files"].append(
                {
                    "image": image_file,
                    "mask": mask_file,
                    "base_name": base_name,
                    "tiles_generated": tiles_generated["total_tiles"],
                    "tiles_with_features": tiles_generated["tiles_with_features"],
                }
            )

            # Aggregate COCO annotations
            if metadata_format == "COCO" and "coco_data" in tiles_generated:
                coco_data = tiles_generated["coco_data"]
                # Add images and annotations
                coco_annotations["images"].extend(coco_data.get("images", []))
                coco_annotations["annotations"].extend(coco_data.get("annotations", []))
                # Merge categories (avoid duplicates)
                for cat in coco_data.get("categories", []):
                    if not any(
                        c["id"] == cat["id"] for c in coco_annotations["categories"]
                    ):
                        coco_annotations["categories"].append(cat)

            # Aggregate YOLO classes
            if metadata_format == "YOLO" and "yolo_classes" in tiles_generated:
                yolo_classes.update(tiles_generated["yolo_classes"])

        except Exception as e:
            if not quiet:
                logger.error(f"ERROR processing {base_name}: {e}")
            batch_stats["failed_files"].append(
                {"image": image_file, "mask": mask_file, "error": str(e)}
            )
            batch_stats["errors"] += 1

    # Save aggregated COCO annotations
    if metadata_format == "COCO" and coco_annotations:
        import json

        coco_path = os.path.join(ann_dir, "instances.json")
        with open(coco_path, "w") as f:
            json.dump(coco_annotations, f, indent=2)
        if not quiet:
            logger.info(f"Saved COCO annotations: {coco_path}")
            logger.info(
                f"  Images: {len(coco_annotations['images'])}, "
                f"Annotations: {len(coco_annotations['annotations'])}, "
                f"Categories: {len(coco_annotations['categories'])}"
            )

    # Save aggregated YOLO classes
    if metadata_format == "YOLO" and yolo_classes:
        classes_path = os.path.join(output_folder, "labels", "classes.txt")
        os.makedirs(os.path.dirname(classes_path), exist_ok=True)
        if batch_class_to_id:
            # Order by class ID (with placeholders for any ID gaps) so that
            # line numbers match the 0-based class indices in YOLO label files.
            sorted_classes = _build_yolo_class_names(batch_class_to_id)
        else:
            sorted_classes = sorted(yolo_classes)
        with open(classes_path, "w") as f:
            for cls in sorted_classes:
                f.write(f"{cls}\n")
        if not quiet:
            logger.info(f"Saved YOLO classes: {classes_path}")
            logger.info(f"  Total classes: {len(sorted_classes)}")

    # Log batch summary
    if not quiet:
        logger.info("=" * 60)
        logger.info("BATCH PROCESSING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total image pairs found: {batch_stats['total_image_pairs']}")
        logger.info(f"Successfully processed: {batch_stats['processed_pairs']}")
        logger.info(f"Failed to process: {len(batch_stats['failed_files'])}")
        logger.info(f"Total tiles generated: {batch_stats['total_tiles']}")
        logger.info(f"Tiles with features: {batch_stats['tiles_with_features']}")

        if batch_stats["total_tiles"] > 0:
            feature_percentage = (
                batch_stats["tiles_with_features"] / batch_stats["total_tiles"]
            ) * 100
            logger.info(f"Feature percentage: {feature_percentage:.1f}%")

        if batch_stats["errors"] > 0:
            logger.info(f"Total errors: {batch_stats['errors']}")

        logger.info(f"Output saved to: {output_folder}")
        logger.info(f"  Images: {output_images_dir}")
        if output_masks_dir is not None:
            logger.info(f"  Masks: {output_masks_dir}")
            if metadata_format in ["PASCAL_VOC", "COCO"] and ann_dir is not None:
                logger.info(f"  Annotations: {ann_dir}")
            elif metadata_format == "YOLO":
                logger.info(f"  Labels: {os.path.join(output_folder, 'labels')}")

        # List failed files if any
        if batch_stats["failed_files"]:
            logger.warning(f"Failed files:")
            for failed in batch_stats["failed_files"]:
                logger.warning(
                    f"  - {os.path.basename(failed['image'])}: {failed['error']}"
                )

    return batch_stats


def _process_image_mask_pair(
    image_file,
    mask_file,
    base_name,
    output_images_dir,
    output_masks_dir,
    global_tile_counter,
    tile_size=256,
    stride=128,
    class_value_field="class",
    buffer_radius=0,
    max_tiles=None,
    all_touched=True,
    skip_empty_tiles=False,
    quiet=False,
    mask_gdf=None,
    use_single_mask_file=False,
    metadata_format="PASCAL_VOC",
    ann_dir=None,
    class_to_id=None,
    unclassified_id=1,
    coco_ann_id_start=1,
    remap_classes=True,
):
    """
    Process a single image-mask pair and save tiles directly to output directories.

    Args:
        mask_gdf (GeoDataFrame, optional): Pre-loaded GeoDataFrame when using single mask file
        use_single_mask_file (bool): If True, spatially filter mask_gdf to image bounds
        class_to_id (dict, optional): Batch-wide mapping from class value to class ID.
            When provided it is used as-is so that class IDs stay consistent across
            all pairs. When None, the mapping is derived from this pair's mask only.
        unclassified_id (int): Class ID for vector features with no usable class value.
        coco_ann_id_start (int): Starting annotation ID for COCO annotations so IDs
            stay globally unique across all image pairs in a batch.

    Returns:
        dict: Statistics for this image-mask pair
    """
    import warnings

    # Determine if mask data is raster or vector (only if mask_file is provided)
    is_class_data_raster = _detect_class_data_type(mask_file, quiet=True)

    # Track statistics
    stats = {
        "total_tiles": 0,
        "tiles_with_features": 0,
        "errors": 0,
    }

    # Initialize COCO/YOLO tracking for this image
    if metadata_format == "COCO":
        stats["coco_data"] = {"images": [], "annotations": [], "categories": []}
        coco_ann_id = coco_ann_id_start
    if metadata_format == "YOLO":
        stats["yolo_classes"] = set()

    # Open the input raster (and keep class raster open across tiles if raster)
    with contextlib.ExitStack() as stack:
        src = stack.enter_context(rasterio.open(image_file))
        class_src = (
            stack.enter_context(rasterio.open(mask_file))
            if (mask_file is not None and is_class_data_raster)
            else None
        )
        # Calculate number of tiles (always >= 1 even when raster is smaller than tile_size)
        num_tiles_x = (
            1
            if src.width <= tile_size
            else math.ceil((src.width - tile_size) / stride) + 1
        )
        num_tiles_y = (
            1
            if src.height <= tile_size
            else math.ceil((src.height - tile_size) / stride) + 1
        )
        total_tiles = num_tiles_x * num_tiles_y

        if max_tiles is None:
            max_tiles = total_tiles

        # Process classification data (only if mask_file is provided)
        # A batch-wide mapping takes precedence so class IDs are consistent
        # across every image/mask pair in the batch.
        use_batch_class_to_id = class_to_id is not None
        if not use_batch_class_to_id:
            class_to_id = {}

        if mask_file is not None and is_class_data_raster:
            if use_batch_class_to_id:
                # The batch scan already collected the classes, so only the CRS
                # check is still needed here (reusing the already-open class_src).
                if class_src is not None and class_src.crs != src.crs:
                    warnings.warn(
                        f"CRS mismatch: Class raster ({class_src.crs}) doesn't "
                        f"match input raster ({src.crs}). Results may be "
                        "misaligned."
                    )
            else:
                class_to_id, _ = _load_class_data_raster(
                    mask_file,
                    src.crs,
                    quiet=True,
                    remap_classes=remap_classes,
                )
        elif mask_file is not None:
            # Load vector class data
            try:
                if use_single_mask_file and mask_gdf is not None:
                    # Using pre-loaded single mask file - spatially filter to image bounds
                    # Get image bounds
                    image_bounds = box(*src.bounds)
                    image_gdf = gpd.GeoDataFrame(
                        {"geometry": [image_bounds]}, crs=src.crs
                    )

                    # Reproject mask if needed
                    if mask_gdf.crs != src.crs:
                        mask_gdf_reprojected = mask_gdf.to_crs(src.crs)
                    else:
                        mask_gdf_reprojected = mask_gdf

                    # Spatially filter features that intersect with image bounds
                    gdf = _query_intersecting(mask_gdf_reprojected, image_bounds).copy()

                    if not quiet and len(gdf) > 0:
                        logger.info(
                            f"  Filtered to {len(gdf)} features intersecting image bounds"
                        )
                else:
                    # Load individual mask file (supports GeoParquet via read_vector)
                    gdf = _read_vector_data(mask_file)

                    # Always reproject to match raster CRS
                    if gdf.crs != src.crs:
                        gdf = gdf.to_crs(src.crs)

                # Apply buffer if specified
                if buffer_radius > 0:
                    gdf["geometry"] = gdf.buffer(buffer_radius)

                # Check if class_value_field exists
                if not use_batch_class_to_id:
                    if class_value_field in gdf.columns:
                        unique_classes = _sort_class_values(
                            gdf[class_value_field].unique()
                        )
                        # Create class mapping
                        class_to_id = _build_class_to_id(
                            unique_classes, remap_classes=remap_classes
                        )
                    else:
                        class_to_id = {1: 1}  # Default mapping
                elif unclassified_id == 0 and not quiet:
                    if class_value_field not in gdf.columns:
                        logger.warning(
                            f"'{class_value_field}' not found in {mask_file} "
                            "while class_to_id was provided. Unmapped features "
                            "will be treated as background (0)."
                        )
                    else:
                        unmapped = [
                            v
                            for v in gdf[class_value_field].dropna().unique()
                            if v not in class_to_id
                        ]
                        if unmapped:
                            logger.warning(
                                f"Class values {unmapped} in '{class_value_field}' "
                                f"({os.path.basename(mask_file)}) are not in "
                                "class_to_id and will be treated as background (0)."
                            )
            except Exception as e:
                raise ValueError(f"Error processing vector data: {e}")

        # Process tiles
        tile_index = 0
        for y in range(num_tiles_y):
            for x in range(num_tiles_x):
                # Compute tile window and bounds
                window, window_transform, window_bounds, minx, miny, maxx, maxy = (
                    _compute_tile_window(
                        x, y, stride, stride, tile_size, tile_size, src
                    )
                )

                # Create label mask (only if mask_file is provided)
                label_mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
                has_features = False

                # Process classification data to create labels
                if mask_file is not None and is_class_data_raster:
                    try:
                        label_mask, has_features = _rasterize_label_from_raster(
                            class_src if class_src is not None else mask_file,
                            minx,
                            miny,
                            maxx,
                            maxy,
                            tile_size,
                            class_to_id,
                            window=window,
                            image_transform=src.transform,
                            window_transform=window_transform,
                            image_crs=src.crs,
                        )
                    except Exception as e:
                        if not quiet:
                            logger.error(f"Error reading class raster window: {e}")
                        stats["errors"] += 1

                elif mask_file is not None:
                    label_mask, has_features, window_features, errs = (
                        _rasterize_label_from_vector(
                            gdf,
                            window_bounds,
                            window_transform,
                            tile_size,
                            class_value_field,
                            class_to_id,
                            all_touched=all_touched,
                            unclassified_id=unclassified_id,
                        )
                    )
                    stats["errors"] += errs

                # Skip tile if no features and skip_empty_tiles is True (only applies when masks are provided)
                if mask_file is not None and skip_empty_tiles and not has_features:
                    continue

                # Check if we've reached max_tiles before saving
                if tile_index >= max_tiles:
                    break

                # Generate unique tile name
                tile_name = f"{base_name}_{global_tile_counter + tile_index:06d}"

                # Pad only when the window hangs off the raster. boundless=True
                # resamples an in-range window of a rotated raster.
                image_data = _read_tile_array(src, window)

                # Export image as GeoTIFF
                image_path = os.path.join(output_images_dir, f"{tile_name}.tif")

                # Create profile for image GeoTIFF
                image_profile = src.profile.copy()
                _use_geotiff_driver(image_profile)
                image_profile.update(
                    {
                        "height": tile_size,
                        "width": tile_size,
                        "count": image_data.shape[0],
                        "transform": window_transform,
                    }
                )

                # Save image as GeoTIFF
                try:
                    with rasterio.open(image_path, "w", **image_profile) as dst:
                        dst.write(image_data)
                    stats["total_tiles"] += 1
                except Exception as e:
                    if not quiet:
                        logger.error(f"ERROR saving image GeoTIFF: {e}")
                    stats["errors"] += 1

                # Export label as GeoTIFF (only if mask_file and output_masks_dir are provided)
                if mask_file is not None and output_masks_dir is not None:
                    # Create profile for label GeoTIFF
                    label_profile = {
                        "driver": "GTiff",
                        "height": tile_size,
                        "width": tile_size,
                        "count": 1,
                        "dtype": "uint8",
                        "crs": src.crs,
                        "transform": window_transform,
                    }

                    label_path = os.path.join(output_masks_dir, f"{tile_name}.tif")
                    try:
                        with rasterio.open(label_path, "w", **label_profile) as dst:
                            dst.write(label_mask.astype(np.uint8), 1)

                        if has_features:
                            stats["tiles_with_features"] += 1
                    except Exception as e:
                        if not quiet:
                            logger.error(f"ERROR saving label GeoTIFF: {e}")
                        stats["errors"] += 1

                # Generate annotation metadata based on format (only if mask_file is provided)
                if (
                    mask_file is not None
                    and metadata_format == "PASCAL_VOC"
                    and ann_dir
                ):
                    # Create PASCAL VOC XML annotation using stdlib ElementTree
                    annotation = ET.Element("annotation")
                    ET.SubElement(annotation, "folder").text = os.path.basename(
                        output_images_dir
                    )
                    ET.SubElement(annotation, "filename").text = f"{tile_name}.tif"
                    ET.SubElement(annotation, "path").text = image_path

                    source = ET.SubElement(annotation, "source")
                    ET.SubElement(source, "database").text = "GeoAI"

                    size = ET.SubElement(annotation, "size")
                    ET.SubElement(size, "width").text = str(tile_size)
                    ET.SubElement(size, "height").text = str(tile_size)
                    ET.SubElement(size, "depth").text = str(image_data.shape[0])

                    ET.SubElement(annotation, "segmented").text = "1"

                    # Find connected components for instance segmentation
                    from scipy import ndimage

                    for class_id in np.unique(label_mask):
                        if class_id == 0:
                            continue

                        class_mask = (label_mask == class_id).astype(np.uint8)
                        labeled_array, num_features = ndimage.label(class_mask)

                        for instance_id in range(1, num_features + 1):
                            instance_mask = labeled_array == instance_id
                            coords = np.argwhere(instance_mask)

                            if len(coords) == 0:
                                continue

                            ymin, xmin = coords.min(axis=0)
                            ymax, xmax = coords.max(axis=0)

                            obj = ET.SubElement(annotation, "object")
                            class_name = next(
                                (k for k, v in class_to_id.items() if v == class_id),
                                str(class_id),
                            )
                            ET.SubElement(obj, "name").text = str(class_name)
                            ET.SubElement(obj, "pose").text = "Unspecified"
                            ET.SubElement(obj, "truncated").text = "0"
                            ET.SubElement(obj, "difficult").text = "0"

                            bndbox = ET.SubElement(obj, "bndbox")
                            ET.SubElement(bndbox, "xmin").text = str(int(xmin))
                            ET.SubElement(bndbox, "ymin").text = str(int(ymin))
                            ET.SubElement(bndbox, "xmax").text = str(int(xmax))
                            ET.SubElement(bndbox, "ymax").text = str(int(ymax))

                    # Save XML file
                    xml_path = os.path.join(ann_dir, f"{tile_name}.xml")
                    tree = ET.ElementTree(annotation)
                    ET.indent(tree, space="  ")
                    tree.write(xml_path, encoding="utf-8")

                elif mask_file is not None and metadata_format == "COCO":
                    # Add COCO image entry
                    image_id = int(global_tile_counter + tile_index)
                    stats["coco_data"]["images"].append(
                        {
                            "id": image_id,
                            "file_name": f"{tile_name}.tif",
                            "width": int(tile_size),
                            "height": int(tile_size),
                        }
                    )

                    # Add COCO categories (only once per unique class)
                    for cat in _build_coco_categories(class_to_id):
                        if not any(
                            c["id"] == cat["id"]
                            for c in stats["coco_data"]["categories"]
                        ):
                            stats["coco_data"]["categories"].append(cat)

                    # Add COCO annotations (instance segmentation)
                    from scipy import ndimage
                    from skimage import measure

                    for class_id in np.unique(label_mask):
                        if class_id == 0:
                            continue

                        class_mask = (label_mask == class_id).astype(np.uint8)
                        labeled_array, num_features = ndimage.label(class_mask)

                        for instance_id in range(1, num_features + 1):
                            instance_mask = (labeled_array == instance_id).astype(
                                np.uint8
                            )
                            coords = np.argwhere(instance_mask)

                            if len(coords) == 0:
                                continue

                            ymin, xmin = coords.min(axis=0)
                            ymax, xmax = coords.max(axis=0)

                            bbox = [
                                int(xmin),
                                int(ymin),
                                int(xmax - xmin + 1),
                                int(ymax - ymin + 1),
                            ]
                            area = int(np.sum(instance_mask))

                            # Find contours for segmentation
                            contours = measure.find_contours(instance_mask, 0.5)
                            segmentation = []
                            for contour in contours:
                                contour = np.flip(contour, axis=1)
                                segmentation_points = contour.ravel().tolist()
                                if len(segmentation_points) >= 6:
                                    segmentation.append(segmentation_points)

                            if segmentation:
                                stats["coco_data"]["annotations"].append(
                                    {
                                        "id": int(coco_ann_id),
                                        "image_id": int(image_id),
                                        "category_id": int(class_id),
                                        "bbox": bbox,
                                        "area": area,
                                        "segmentation": segmentation,
                                        "iscrowd": 0,
                                    }
                                )
                                coco_ann_id += 1

                elif mask_file is not None and metadata_format == "YOLO":
                    # Create YOLO labels directory if needed
                    labels_dir = os.path.join(
                        os.path.dirname(output_images_dir), "labels"
                    )
                    os.makedirs(labels_dir, exist_ok=True)

                    # Generate YOLO annotation file
                    yolo_path = os.path.join(labels_dir, f"{tile_name}.txt")
                    from scipy import ndimage

                    with open(yolo_path, "w") as yolo_file:
                        for class_id in np.unique(label_mask):
                            if class_id == 0:
                                continue

                            # Track class for classes.txt
                            class_name = next(
                                (k for k, v in class_to_id.items() if v == class_id),
                                str(class_id),
                            )
                            stats["yolo_classes"].add(class_name)

                            class_mask = (label_mask == class_id).astype(np.uint8)
                            labeled_array, num_features = ndimage.label(class_mask)

                            for instance_id in range(1, num_features + 1):
                                instance_mask = labeled_array == instance_id
                                coords = np.argwhere(instance_mask)

                                if len(coords) == 0:
                                    continue

                                ymin, xmin = coords.min(axis=0)
                                ymax, xmax = coords.max(axis=0)

                                # Convert to YOLO format (normalized center coordinates)
                                x_center = ((xmin + xmax + 1) / 2) / tile_size
                                y_center = ((ymin + ymax + 1) / 2) / tile_size
                                width = (xmax - xmin + 1) / tile_size
                                height = (ymax - ymin + 1) / tile_size

                                # YOLO uses 0-based class indices
                                yolo_class_id = class_id - 1
                                yolo_file.write(
                                    f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
                                )

                tile_index += 1
                if tile_index >= max_tiles:
                    break

            if tile_index >= max_tiles:
                break

    if metadata_format == "COCO":
        stats["next_coco_ann_id"] = coco_ann_id

    return stats


def export_training_data(
    in_raster,
    out_folder,
    in_class_data,
    image_chip_format="GEOTIFF",
    tile_size_x=256,
    tile_size_y=256,
    stride_x=None,
    stride_y=None,
    output_nofeature_tiles=True,
    metadata_format="PASCAL_VOC",
    start_index=0,
    class_value_field="class",
    buffer_radius=0,
    in_mask_polygons=None,
    rotation_angle=0,
    reference_system=None,
    blacken_around_feature=False,
    crop_mode="FIXED_SIZE",  # Implemented but not fully used yet
    in_raster2=None,
    in_instance_data=None,
    instance_class_value_field=None,  # Implemented but not fully used yet
    min_polygon_overlap_ratio=0.0,
    all_touched=True,
    save_geotiff=True,
    quiet=False,
    class_to_id=None,
    remap_classes=True,
):
    """
    Export training data for deep learning using TorchGeo with progress bar.

    Args:
        in_raster (str): Path to input raster image.
        out_folder (str): Output folder path where chips and labels will be saved.
        in_class_data (str): Path to vector file containing class polygons.
        image_chip_format (str): Output image format (PNG, JPEG, TIFF, GEOTIFF).
        tile_size_x (int): Width of image chips in pixels.
        tile_size_y (int): Height of image chips in pixels.
        stride_x (int): Horizontal stride between chips. If None, uses tile_size_x.
        stride_y (int): Vertical stride between chips. If None, uses tile_size_y.
        output_nofeature_tiles (bool): Whether to export chips without features.
        metadata_format (str): Output metadata format (PASCAL_VOC, KITTI, COCO).
        start_index (int): Starting index for chip filenames.
        class_value_field (str): Field name in in_class_data containing class values.
        buffer_radius (float): Buffer radius around features (in CRS units).
        in_mask_polygons (str): Path to vector file containing mask polygons.
        rotation_angle (float): Deterministic counterclockwise rotation angle
            in degrees applied jointly to exported image chips, label masks,
            and detection annotations. Defaults to 0 (no rotation).
        reference_system (str): Reference system code.
        blacken_around_feature (bool): Whether to mask areas outside of features.
        crop_mode (str): Crop mode (FIXED_SIZE, CENTERED_ON_FEATURE).
        in_raster2 (str): Path to secondary raster image.
        in_instance_data (str): Path to vector file containing instance polygons.
        instance_class_value_field (str): Field name in in_instance_data for instance classes.
        min_polygon_overlap_ratio (float): Minimum overlap ratio for polygons.
        all_touched (bool): Whether to use all_touched=True in rasterization.
        save_geotiff (bool): Whether to save as GeoTIFF with georeferencing.
        quiet (bool): If True, suppress most output messages.
        class_to_id (dict, optional): Explicit mapping from original class values
            to output integer class IDs in ``[0, 255]`` (``0`` represents
            background). Takes precedence over ``remap_classes``. Defaults to None.
        remap_classes (bool, optional): If True (default), remap discovered
            unique class values to consecutive 1-based integers (``1..N``).
            If False, preserve original integer class values in ``[0, 255]``.
            Ignored when ``class_to_id`` is provided. Defaults to True.
    """
    validated_class_to_id = (
        _validate_class_to_id(class_to_id) if class_to_id is not None else None
    )

    # Create output directories
    image_dir = os.path.join(out_folder, "images")
    os.makedirs(image_dir, exist_ok=True)

    label_dir = os.path.join(out_folder, "labels")
    os.makedirs(label_dir, exist_ok=True)

    # Define annotation directories based on metadata format
    if metadata_format == "PASCAL_VOC":
        ann_dir = os.path.join(out_folder, "annotations")
        os.makedirs(ann_dir, exist_ok=True)
    elif metadata_format == "COCO":
        ann_dir = os.path.join(out_folder, "annotations")
        os.makedirs(ann_dir, exist_ok=True)
        # Initialize COCO annotations dictionary
        coco_annotations = {"images": [], "annotations": [], "categories": []}

    # Initialize statistics dictionary
    stats = {
        "total_tiles": 0,
        "tiles_with_features": 0,
        "feature_pixels": 0,
        "errors": 0,
    }

    # Open raster(s) with ExitStack so secondary raster is always closed
    with contextlib.ExitStack() as stack:
        src = stack.enter_context(rasterio.open(in_raster))
        if not quiet:
            logger.info(f"Raster info for {in_raster}:")
            logger.info(f"  CRS: {src.crs}")
            logger.info(f"  Dimensions: {src.width} x {src.height}")
            logger.info(f"  Bounds: {src.bounds}")

        # Set defaults for stride if not provided
        if stride_x is None:
            stride_x = tile_size_x
        if stride_y is None:
            stride_y = tile_size_y

        # Calculate number of tiles in x and y directions (always >= 1)
        num_tiles_x = (
            1
            if src.width <= tile_size_x
            else math.ceil((src.width - tile_size_x) / stride_x) + 1
        )
        num_tiles_y = (
            1
            if src.height <= tile_size_y
            else math.ceil((src.height - tile_size_y) / stride_y) + 1
        )
        total_tiles = num_tiles_x * num_tiles_y

        # Read class data
        gdf = _read_vector_data(in_class_data)
        if not quiet:
            logger.info(f"Loaded {len(gdf)} features from {in_class_data}")
            logger.info(f"Available columns: {gdf.columns.tolist()}")
            logger.info(f"GeoJSON CRS: {gdf.crs}")

        # Check if class_value_field exists
        if class_value_field not in gdf.columns:
            if not quiet:
                logger.warning(
                    f"'{class_value_field}' field not found in the input data. Using default class value 1."
                )
            # Add a default class column
            gdf[class_value_field] = 1
            unique_classes = [1]
        else:
            if gdf[class_value_field].isna().any():
                raise ValueError(
                    f"Column '{class_value_field}' contains null/NaN class values. "
                    "Remove or fill null class labels before calling export_training_data."
                )
            # Print unique classes for debugging
            unique_classes = _sort_class_values(gdf[class_value_field].unique())
            if not quiet:
                logger.info(
                    f"Found {len(unique_classes)} unique classes: {unique_classes}"
                )

        # CRITICAL: Always reproject to match raster CRS to ensure proper alignment
        if gdf.crs != src.crs:
            if not quiet:
                logger.info(f"Reprojecting features from {gdf.crs} to {src.crs}")
            gdf = gdf.to_crs(src.crs)
        elif reference_system and gdf.crs != reference_system:
            if not quiet:
                logger.info(
                    f"Reprojecting features to specified reference system {reference_system}"
                )
            gdf = gdf.to_crs(reference_system)

        # Check overlap between raster and vector data
        raster_bounds = box(*src.bounds)
        vector_bounds = box(*gdf.total_bounds)
        if not raster_bounds.intersects(vector_bounds):
            if not quiet:
                logger.warning(
                    "The vector data doesn't intersect with the raster extent!"
                )
                logger.warning(f"Raster bounds: {src.bounds}")
                logger.warning(f"Vector bounds: {gdf.total_bounds}")
        elif vector_bounds.area > 0:
            overlap = (
                raster_bounds.intersection(vector_bounds).area / vector_bounds.area
            )
            if not quiet:
                logger.info(f"Overlap between raster and vector: {overlap:.2%}")

        # Apply buffer if specified
        if buffer_radius > 0:
            gdf["geometry"] = gdf.buffer(buffer_radius)

        # Initialize class mapping
        if validated_class_to_id is not None:
            resolved_class_to_id = validated_class_to_id
            unclassified_id = 0
            unmapped = [v for v in unique_classes if v not in resolved_class_to_id]
            if unmapped and not quiet:
                logger.warning(
                    f"Class values {unmapped} in '{class_value_field}' are "
                    "not in class_to_id and will be treated as background (0)."
                )
        else:
            resolved_class_to_id = _build_class_to_id(
                unique_classes, remap_classes=remap_classes
            )
            unclassified_id = 1

        stats["class_to_id"] = dict(resolved_class_to_id)

        # Store category info for COCO format
        if metadata_format == "COCO":
            coco_annotations["categories"].extend(
                _build_coco_categories(resolved_class_to_id)
            )

        # Load mask polygons if provided
        mask_gdf = None
        if in_mask_polygons:
            mask_gdf = _read_vector_data(in_mask_polygons)
            if reference_system:
                mask_gdf = mask_gdf.to_crs(reference_system)
            elif mask_gdf.crs != src.crs:
                mask_gdf = mask_gdf.to_crs(src.crs)

        # Process instance data if provided
        instance_gdf = None
        if in_instance_data:
            instance_gdf = _read_vector_data(in_instance_data)
            if reference_system:
                instance_gdf = instance_gdf.to_crs(reference_system)
            elif instance_gdf.crs != src.crs:
                instance_gdf = instance_gdf.to_crs(src.crs)

        # Load secondary raster if provided (managed by ExitStack)
        src2 = None
        if in_raster2:
            src2 = stack.enter_context(rasterio.open(in_raster2))

        # Lazy-import torchvision functional rotation only when needed
        rotate_fn = None
        interp_bilinear = None
        interp_nearest = None
        if rotation_angle != 0:
            from torchvision.transforms import InterpolationMode
            from torchvision.transforms import functional as TF

            rotate_fn = TF.rotate
            interp_bilinear = InterpolationMode.BILINEAR
            interp_nearest = InterpolationMode.NEAREST

        # Build positive-mapped feature set for feature-centered cropping and
        # canonical target-ID names for merged PASCAL VOC annotations.
        if len(gdf) > 0:
            positive_mask = [
                resolved_class_to_id.get(val, unclassified_id) > 0
                for val in gdf[class_value_field]
            ]
            positive_gdf = gdf if all(positive_mask) else gdf.loc[positive_mask]
        else:
            positive_gdf = gdf
        voc_id_to_name = _canonical_id_to_name(resolved_class_to_id)

        # Initialize annotation ID for COCO format
        ann_id = 0

        # Create progress bar
        pbar = tqdm(
            total=total_tiles,
            desc=f"Generating tiles (with features: 0)",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            disable=quiet,
        )

        # Generate tiles
        chip_index = start_index
        for y in range(num_tiles_y):
            for x in range(num_tiles_x):
                # Calculate window coordinates
                window_x = x * stride_x
                window_y = y * stride_y

                # Adjust for edge cases
                if window_x + tile_size_x > src.width:
                    window_x = max(0, src.width - tile_size_x)
                if window_y + tile_size_y > src.height:
                    window_y = max(0, src.height - tile_size_y)

                # Adjust window based on crop_mode
                if crop_mode == "CENTERED_ON_FEATURE" and len(positive_gdf) > 0:
                    # Find the nearest feature to the center of this window
                    window_center_x = window_x + tile_size_x // 2
                    window_center_y = window_y + tile_size_y // 2

                    # Convert center to world coordinates
                    center_x, center_y = src.xy(window_center_y, window_center_x)
                    center_point = gpd.points_from_xy([center_x], [center_y])[0]

                    # Find nearest feature
                    distances = positive_gdf.geometry.distance(center_point)
                    nearest_idx = distances.idxmin()
                    nearest_feature = positive_gdf.loc[nearest_idx]

                    # Get centroid of nearest feature
                    feature_centroid = nearest_feature.geometry.centroid

                    # Convert feature centroid to pixel coordinates
                    feature_row, feature_col = src.index(
                        feature_centroid.x, feature_centroid.y
                    )

                    # Adjust window to center on feature
                    window_x = max(
                        0,
                        min(
                            max(0, src.width - tile_size_x),
                            feature_col - tile_size_x // 2,
                        ),
                    )
                    window_y = max(
                        0,
                        min(
                            max(0, src.height - tile_size_y),
                            feature_row - tile_size_y // 2,
                        ),
                    )

                # Define window
                window = Window(window_x, window_y, tile_size_x, tile_size_y)

                # Get window transform and bounds in source CRS
                window_transform = src.window_transform(window)

                # Calculate window bounds more explicitly and accurately
                minx = window_transform[2]  # Upper left x
                maxy = window_transform[5]  # Upper left y
                maxx = minx + tile_size_x * window_transform[0]  # Add width
                miny = (
                    maxy + tile_size_y * window_transform[4]
                )  # Add height (note: transform[4] is typically negative)

                unrotated_window_bounds = box(minx, miny, maxx, maxy)
                export_transform = window_transform
                export_bounds_geom = unrotated_window_bounds
                window_bounds = unrotated_window_bounds

                # Apply rotation if specified: export_transform maps rotated
                # output pixels back to source world coordinates, and only
                # features inside both the read window and the inverse-rotated
                # output footprint remain visible after rotation.
                if rotation_angle != 0:
                    cx = tile_size_x / 2.0
                    cy = tile_size_y / 2.0
                    export_transform = (
                        window_transform
                        * rasterio.transform.Affine.translation(cx, cy)
                        * rasterio.transform.Affine.rotation(float(rotation_angle))
                        * rasterio.transform.Affine.translation(-cx, -cy)
                    )
                    export_bounds_geom = Polygon(
                        [
                            export_transform * (0, 0),
                            export_transform * (tile_size_x, 0),
                            export_transform * (tile_size_x, tile_size_y),
                            export_transform * (0, tile_size_y),
                        ]
                    )
                    window_bounds = unrotated_window_bounds.intersection(
                        export_bounds_geom
                    )

                # Find features that intersect with window
                window_features = _query_intersecting(gdf, window_bounds)
                had_intersecting_features = len(window_features) > 0
                if len(window_features) > 0:
                    keep_mask = [
                        resolved_class_to_id.get(val, unclassified_id) > 0
                        for val in window_features[class_value_field]
                    ]
                    if not all(keep_mask):
                        window_features = window_features.loc[keep_mask]

                # Process instance data if provided
                window_instances = None
                if instance_gdf is not None and instance_class_value_field is not None:
                    window_instances = _query_intersecting(instance_gdf, window_bounds)
                    if len(window_instances) > 0:
                        if not quiet:
                            pbar.write(
                                f"Found {len(window_instances)} instances in tile {chip_index}"
                            )

                # Skip if no features and output_nofeature_tiles is False
                if not output_nofeature_tiles and len(window_features) == 0:
                    pbar.update(1)  # Still update progress bar
                    continue

                # Check polygon overlap ratio if specified
                if min_polygon_overlap_ratio > 0 and len(window_features) > 0:
                    valid_features = []
                    for _, feature in window_features.iterrows():
                        overlap_ratio = (
                            feature.geometry.intersection(window_bounds).area
                            / feature.geometry.area
                        )
                        if overlap_ratio >= min_polygon_overlap_ratio:
                            valid_features.append(feature)

                    if len(valid_features) > 0:
                        window_features = gpd.GeoDataFrame(valid_features)
                    elif not output_nofeature_tiles:
                        pbar.update(1)  # Still update progress bar
                        continue

                # Apply mask if provided
                if mask_gdf is not None:
                    mask_features = _query_intersecting(mask_gdf, window_bounds)
                    if len(mask_features) == 0:
                        pbar.update(1)  # Still update progress bar
                        continue

                # Read image data (boundless=True pads when raster is smaller than tile size)
                orig_image_data = src.read(window=window, boundless=True)
                primary_band_count = orig_image_data.shape[0]
                geotiff_data = orig_image_data.copy()

                # Create a normalized copy for regular image formats
                image_data = orig_image_data.copy().astype(np.float32)

                # Normalize image data for processing (guarding constant bands)
                for band in range(image_data.shape[0]):
                    band_min, band_max = np.percentile(image_data[band], (1, 99))
                    if band_max > band_min:
                        image_data[band] = np.clip(
                            (image_data[band] - band_min) / (band_max - band_min), 0, 1
                        )
                    else:
                        if 0.0 <= band_min <= 1.0 and 0.0 <= band_max <= 1.0:
                            image_data[band] = np.clip(image_data[band], 0.0, 1.0)
                        else:
                            image_data[band] = 0.0

                # Read secondary image data if provided
                if src2:
                    image_data2 = src2.read(window=window, boundless=True)
                    common_dtype = np.result_type(geotiff_data.dtype, image_data2.dtype)
                    geotiff_data = np.vstack(
                        (
                            geotiff_data.astype(common_dtype, copy=False),
                            image_data2.astype(common_dtype, copy=False),
                        )
                    )
                    image_data2_norm = image_data2.astype(np.float32)
                    for band in range(image_data2_norm.shape[0]):
                        bmin, bmax = np.percentile(image_data2_norm[band], (1, 99))
                        if bmax > bmin:
                            image_data2_norm[band] = np.clip(
                                (image_data2_norm[band] - bmin) / (bmax - bmin), 0, 1
                            )
                        else:
                            if 0.0 <= bmin <= 1.0 and 0.0 <= bmax <= 1.0:
                                image_data2_norm[band] = np.clip(
                                    image_data2_norm[band], 0.0, 1.0
                                )
                            else:
                                image_data2_norm[band] = 0.0
                    # Stack the two images
                    image_data = np.vstack((image_data, image_data2_norm))

                # Apply blacken_around_feature if needed
                if blacken_around_feature and len(window_features) > 0:
                    mask = features.rasterize(
                        [
                            (feature.geometry, 1)
                            for _, feature in window_features.iterrows()
                        ],
                        out_shape=(tile_size_y, tile_size_x),
                        transform=window_transform,
                        fill=0,
                    ).astype(bool)

                    # Apply mask to both processed and GeoTIFF image arrays
                    image_data[:, ~mask] = 0
                    geotiff_data[:, ~mask] = 0

                # Create label mask before rotation so image, geotiff, and label
                # are rotated jointly with the exact same deterministic angle.
                label_mask = np.zeros((tile_size_y, tile_size_x), dtype=np.uint8)
                has_features = False

                if len(window_features) > 0:
                    for idx, feature in window_features.iterrows():
                        # Get class value
                        class_val = (
                            feature[class_value_field]
                            if class_value_field in feature
                            else 1
                        )
                        # Map class value through class_to_id for consistent IDs
                        class_id = resolved_class_to_id.get(class_val, unclassified_id)
                        if class_id == 0:
                            continue

                        # Get the geometry in pixel coordinates (clip to the
                        # unrotated read window so boundary pixels rotate cleanly)
                        geom = feature.geometry.intersection(unrotated_window_bounds)
                        if not geom.is_empty:
                            try:
                                # Rasterize the feature
                                feature_mask = features.rasterize(
                                    [(geom, class_id)],
                                    out_shape=(tile_size_y, tile_size_x),
                                    transform=window_transform,
                                    fill=0,
                                    all_touched=all_touched,
                                )

                                # Update mask with higher class values taking precedence
                                label_mask = np.maximum(label_mask, feature_mask)

                                # Check if any pixels were added
                                if np.any(feature_mask):
                                    has_features = True
                            except Exception as e:
                                if not quiet:
                                    pbar.write(f"Error rasterizing feature {idx}: {e}")
                                stats["errors"] += 1

                export_valid_mask = None
                export_nodata_override = None

                # Apply joint deterministic rotation to image_data, geotiff_data,
                # and label_mask using the exact same angle.
                if rotate_fn is not None:
                    angle = float(rotation_angle)
                    rem = angle % 90.0
                    is_quarter_turn = math.isclose(
                        rem, 0.0, abs_tol=1e-9
                    ) or math.isclose(rem, 90.0, abs_tol=1e-9)
                    k_quarter = int(round(angle / 90.0)) % 4 if is_quarter_turn else 0
                    can_rot90 = is_quarter_turn and (
                        k_quarter % 2 == 0 or tile_size_x == tile_size_y
                    )

                    if can_rot90:
                        image_data = np.ascontiguousarray(
                            np.rot90(image_data, k=k_quarter, axes=(-2, -1))
                        )
                        geotiff_data = np.ascontiguousarray(
                            np.rot90(geotiff_data, k=k_quarter, axes=(-2, -1))
                        )
                        label_mask = np.ascontiguousarray(
                            np.rot90(label_mask, k=k_quarter, axes=(-2, -1))
                        ).astype(np.uint8)
                    else:
                        image_tensor = torch.from_numpy(image_data)
                        image_data = rotate_fn(
                            image_tensor, angle, interpolation=interp_bilinear
                        ).numpy()

                        geotiff_dtype = geotiff_data.dtype
                        needs_f64 = geotiff_dtype in (
                            np.int32,
                            np.uint32,
                            np.int64,
                            np.uint64,
                            np.float64,
                        )
                        work_dtype = np.float64 if needs_f64 else np.float32
                        nodata_val = src.nodata
                        nodata_val2 = src2.nodata if src2 else None
                        nodata_is_nan = (
                            nodata_val is not None
                            and isinstance(nodata_val, (float, np.floating))
                            and np.isnan(nodata_val)
                        )
                        nodata2_is_nan = (
                            nodata_val2 is not None
                            and isinstance(nodata_val2, (float, np.floating))
                            and np.isnan(nodata_val2)
                        )
                        geo_work = geotiff_data.astype(work_dtype)
                        if nodata_val is not None or nodata_val2 is not None:
                            valid_mask = np.isfinite(geo_work)
                            if nodata_val is not None and not nodata_is_nan:
                                valid_mask[:primary_band_count] &= (
                                    geotiff_data[:primary_band_count] != nodata_val
                                )
                            if (
                                src2 is not None
                                and nodata_val2 is not None
                                and not nodata2_is_nan
                            ):
                                valid_mask[primary_band_count:] &= (
                                    geotiff_data[primary_band_count:] != nodata_val2
                                )
                            geo_masked = np.where(valid_mask, geo_work, 0.0)
                            geo_aug = rotate_fn(
                                torch.from_numpy(geo_masked),
                                angle,
                                interpolation=interp_bilinear,
                            ).numpy()
                            weight_aug = rotate_fn(
                                torch.from_numpy(valid_mask.astype(work_dtype)),
                                angle,
                                interpolation=interp_bilinear,
                            ).numpy()
                            valid_rot = weight_aug > 0.5
                            geo_norm = np.divide(
                                geo_aug,
                                weight_aug,
                                out=np.zeros_like(geo_aug),
                                where=valid_rot,
                            )
                            fill_nodata = (
                                nodata_val if nodata_val is not None else nodata_val2
                            )
                            fill_is_nan = (
                                nodata_is_nan
                                if nodata_val is not None
                                else nodata2_is_nan
                            )
                            distinct_src_nodata = src2 is not None and (
                                nodata_val != nodata_val2
                                and not (nodata_is_nan and nodata2_is_nan)
                            )
                            if distinct_src_nodata:
                                export_valid_mask = np.all(valid_rot, axis=0)
                                export_nodata_override = None
                            elif nodata_val is None and nodata_val2 is not None:
                                export_nodata_override = nodata_val2
                            if np.issubdtype(geotiff_dtype, np.integer):
                                info = np.iinfo(geotiff_dtype)
                                geotiff_data = np.clip(
                                    np.rint(geo_norm), info.min, info.max
                                ).astype(geotiff_dtype)
                                if (
                                    not distinct_src_nodata
                                    and fill_nodata is not None
                                    and not fill_is_nan
                                    and np.isfinite(fill_nodata)
                                    and info.min <= fill_nodata <= info.max
                                ):
                                    geotiff_data[~valid_rot] = geotiff_dtype.type(
                                        int(fill_nodata)
                                    )
                            else:
                                geotiff_data = geo_norm.astype(geotiff_dtype)
                                if not distinct_src_nodata:
                                    geotiff_data[~valid_rot] = geotiff_dtype.type(
                                        np.nan if fill_is_nan else fill_nodata
                                    )
                        else:
                            geo_tensor = torch.from_numpy(geo_work)
                            geo_aug = rotate_fn(
                                geo_tensor, angle, interpolation=interp_bilinear
                            ).numpy()
                            if np.issubdtype(geotiff_dtype, np.integer):
                                info = np.iinfo(geotiff_dtype)
                                geotiff_data = np.clip(
                                    np.rint(geo_aug), info.min, info.max
                                ).astype(geotiff_dtype)
                            else:
                                geotiff_data = geo_aug.astype(geotiff_dtype)

                        label_tensor = torch.from_numpy(label_mask).unsqueeze(0)
                        label_mask = (
                            rotate_fn(label_tensor, angle, interpolation=interp_nearest)
                            .squeeze(0)
                            .numpy()
                            .astype(np.uint8)
                        )
                    has_features = bool(np.any(label_mask > 0))

                # Create a processed version for regular image formats
                processed_image = np.clip(image_data * 255.0, 0, 255).astype(np.uint8)
                image_written = False

                # Save as GeoTIFF if requested
                if save_geotiff or image_chip_format.upper() in [
                    "TIFF",
                    "TIF",
                    "GEOTIFF",
                ]:
                    # Standardize extension to .tif for GeoTIFF files
                    image_filename = f"tile_{chip_index:06d}.tif"
                    image_path = os.path.join(image_dir, image_filename)

                    # Create profile for the GeoTIFF (updating count/dtype if transformed)
                    profile = src.profile.copy()
                    _use_geotiff_driver(profile)
                    profile.update(
                        {
                            "height": tile_size_y,
                            "width": tile_size_x,
                            "count": geotiff_data.shape[0],
                            "dtype": geotiff_data.dtype,
                            "transform": export_transform,
                        }
                    )
                    if export_valid_mask is not None:
                        profile["nodata"] = None
                    elif export_nodata_override is not None:
                        profile["nodata"] = export_nodata_override

                    # Save the GeoTIFF with transformed image data
                    try:
                        with rasterio.open(image_path, "w", **profile) as dst:
                            dst.write(geotiff_data)
                            if export_valid_mask is not None:
                                dst.write_mask(
                                    (export_valid_mask.astype(np.uint8) * 255)
                                )
                        stats["total_tiles"] += 1
                        image_written = True
                    except Exception as e:
                        if not quiet:
                            pbar.write(
                                f"ERROR saving image GeoTIFF for tile {chip_index}: {e}"
                            )
                        stats["errors"] += 1
                else:
                    # For non-GeoTIFF formats, use PIL to save the image
                    image_filename = (
                        f"tile_{chip_index:06d}.{image_chip_format.lower()}"
                    )
                    image_path = os.path.join(image_dir, image_filename)

                    # Create PIL image for saving
                    if processed_image.shape[0] == 1:
                        img = Image.fromarray(processed_image[0])
                    elif processed_image.shape[0] == 3:
                        # For RGB, need to transpose and make sure it's the right data type
                        rgb_data = np.transpose(processed_image, (1, 2, 0))
                        img = Image.fromarray(rgb_data)
                    else:
                        # For multiband images, save only RGB or first three bands
                        rgb_data = np.transpose(processed_image[:3], (1, 2, 0))
                        img = Image.fromarray(rgb_data)

                    # Save image
                    try:
                        img.save(image_path)
                        stats["total_tiles"] += 1
                        image_written = True
                    except Exception as e:
                        if not quiet:
                            pbar.write(f"ERROR saving image for tile {chip_index}: {e}")
                        stats["errors"] += 1

                # Save label as GeoTIFF
                label_filename = f"tile_{chip_index:06d}.tif"
                label_path = os.path.join(label_dir, label_filename)

                # Create profile for label GeoTIFF
                label_profile = {
                    "driver": "GTiff",
                    "height": tile_size_y,
                    "width": tile_size_x,
                    "count": 1,
                    "dtype": "uint8",
                    "crs": src.crs,
                    "transform": export_transform,
                }

                # Save label GeoTIFF
                try:
                    with rasterio.open(label_path, "w", **label_profile) as dst:
                        dst.write(label_mask, 1)

                    if has_features:
                        pixel_count = np.count_nonzero(label_mask)
                        stats["tiles_with_features"] += 1
                        stats["feature_pixels"] += pixel_count
                except Exception as e:
                    if not quiet:
                        pbar.write(f"ERROR saving label for tile {chip_index}: {e}")
                    stats["errors"] += 1

                # Also save a PNG version for easy visualization if requested
                if metadata_format == "PASCAL_VOC":
                    try:
                        # Ensure correct data type for PIL
                        png_label = label_mask.astype(np.uint8)
                        label_img = Image.fromarray(png_label)
                        label_png_path = os.path.join(
                            label_dir, f"tile_{chip_index:06d}.png"
                        )
                        label_img.save(label_png_path)
                    except Exception as e:
                        if not quiet:
                            pbar.write(
                                f"ERROR saving PNG label for tile {chip_index}: {e}"
                            )
                            pbar.write(
                                f"  Label mask shape: {label_mask.shape}, dtype: {label_mask.dtype}"
                            )
                            # Try again with explicit conversion
                            try:
                                # Alternative approach for problematic arrays
                                png_data = np.zeros(
                                    (tile_size_y, tile_size_x), dtype=np.uint8
                                )
                                np.copyto(png_data, label_mask, casting="unsafe")
                                label_img = Image.fromarray(png_data)
                                label_img.save(label_png_path)
                                pbar.write(
                                    f"  Succeeded using alternative conversion method"
                                )
                            except Exception as e2:
                                pbar.write(f"  Second attempt also failed: {e2}")
                                stats["errors"] += 1

                # Generate annotations
                if metadata_format == "PASCAL_VOC" and len(window_features) > 0:
                    # Create XML annotation
                    root = ET.Element("annotation")
                    ET.SubElement(root, "folder").text = "images"
                    ET.SubElement(root, "filename").text = image_filename

                    size = ET.SubElement(root, "size")
                    ET.SubElement(size, "width").text = str(tile_size_x)
                    ET.SubElement(size, "height").text = str(tile_size_y)
                    ET.SubElement(size, "depth").text = str(min(image_data.shape[0], 3))

                    # Add georeference information
                    geo = ET.SubElement(root, "georeference")
                    ET.SubElement(geo, "crs").text = str(src.crs)
                    ET.SubElement(geo, "transform").text = str(
                        export_transform
                    ).replace("\n", "")
                    exp_minx, exp_miny, exp_maxx, exp_maxy = (
                        export_bounds_geom.bounds
                        if rotation_angle != 0
                        else (minx, miny, maxx, maxy)
                    )
                    ET.SubElement(geo, "bounds").text = (
                        f"{exp_minx}, {exp_miny}, {exp_maxx}, {exp_maxy}"
                    )

                    clip_bounds = window_bounds
                    for _, feature in window_features.iterrows():
                        pixel_bbox = _compute_feature_pixel_bbox(
                            feature.geometry,
                            clip_bounds,
                            window_transform,
                            tile_size_x,
                            tile_size_y,
                            rotation_angle=rotation_angle,
                        )
                        if pixel_bbox is None:
                            continue
                        xmin, ymin, xmax, ymax = pixel_bbox

                        obj = ET.SubElement(root, "object")
                        raw_class_val = feature[class_value_field]
                        resolved_voc_id = resolved_class_to_id.get(
                            raw_class_val, unclassified_id
                        )
                        ET.SubElement(obj, "name").text = voc_id_to_name.get(
                            int(resolved_voc_id), str(raw_class_val)
                        )
                        ET.SubElement(obj, "difficult").text = "0"

                        bbox = ET.SubElement(obj, "bndbox")
                        ET.SubElement(bbox, "xmin").text = str(xmin)
                        ET.SubElement(bbox, "ymin").text = str(ymin)
                        ET.SubElement(bbox, "xmax").text = str(xmax)
                        ET.SubElement(bbox, "ymax").text = str(ymax)

                    # Save XML
                    try:
                        tree = ET.ElementTree(root)
                        xml_path = os.path.join(ann_dir, f"tile_{chip_index:06d}.xml")
                        tree.write(xml_path)
                    except Exception as e:
                        if not quiet:
                            pbar.write(
                                f"ERROR saving XML annotation for tile {chip_index}: {e}"
                            )
                        stats["errors"] += 1

                elif (
                    metadata_format == "COCO"
                    and image_written
                    and had_intersecting_features
                ):
                    # Register saved chip in COCO (including negative chips
                    # whose intersecting features were filtered to background)
                    image_id = chip_index
                    coco_annotations["images"].append(
                        {
                            "id": image_id,
                            "file_name": image_filename,
                            "width": tile_size_x,
                            "height": tile_size_y,
                            "crs": str(src.crs),
                            "transform": str(export_transform),
                        }
                    )

                    # Add annotations for each feature
                    clip_bounds = window_bounds
                    for _, feature in window_features.iterrows():
                        pixel_bbox = _compute_feature_pixel_bbox(
                            feature.geometry,
                            clip_bounds,
                            window_transform,
                            tile_size_x,
                            tile_size_y,
                            rotation_angle=rotation_angle,
                        )
                        if pixel_bbox is None:
                            continue
                        xmin, ymin, xmax, ymax = pixel_bbox

                        width = xmax - xmin
                        height = ymax - ymin

                        # Add annotation
                        category_id = resolved_class_to_id.get(
                            feature[class_value_field], unclassified_id
                        )
                        if category_id == 0:
                            continue
                        ann_id += 1

                        coco_annotations["annotations"].append(
                            {
                                "id": ann_id,
                                "image_id": image_id,
                                "category_id": category_id,
                                "bbox": [xmin, ymin, width, height],
                                "area": width * height,
                                "iscrowd": 0,
                            }
                        )

                # Update progress bar (refresh=False so tqdm throttles redraws)
                pbar.set_description(
                    f"Generated: {stats['total_tiles']}, With features: {stats['tiles_with_features']}",
                    refresh=False,
                )
                pbar.update(1)

                chip_index += 1

        # Close progress bar
        pbar.close()

        # Save COCO annotations if applicable
        if metadata_format == "COCO":
            try:
                with open(os.path.join(ann_dir, "instances.json"), "w") as f:
                    json.dump(coco_annotations, f)
            except Exception as e:
                if not quiet:
                    logger.error(f"ERROR saving COCO annotations: {e}")
                stats["errors"] += 1

    # Log summary
    if not quiet:
        _log_export_summary(
            stats,
            out_folder,
            total_tiles,
            image_dir,
            label_dir=label_dir,
            in_class_data=in_class_data,
            start_index=start_index,
        )

    # Return statistics
    return stats, out_folder


# ===========================================================================
# Spatial train/val/test splitting and pre-training dataset audit
# ===========================================================================


def _normalize_aoi_geometry(aoi: Any, target_crs: Any = None) -> Any:
    """Convert a bbox, Shapely geometry, GeoJSON dict, GeoDataFrame, or file path to a Shapely geometry."""
    from shapely.geometry import shape
    from shapely.geometry.base import BaseGeometry
    from shapely.ops import unary_union

    geom = None
    src_crs = None

    if isinstance(aoi, BaseGeometry):
        geom = aoi
    elif isinstance(aoi, gpd.GeoDataFrame):
        src_crs = aoi.crs
        geom = unary_union(
            [g for g in aoi.geometry if g is not None and not g.is_empty]
        )
    elif isinstance(aoi, (list, tuple)) and len(aoi) == 4:
        minx, miny, maxx, maxy = (float(v) for v in aoi)
        if minx >= maxx or miny >= maxy:
            raise ValueError(
                f"Invalid AOI bbox {aoi!r}: expected (minx, miny, maxx, maxy) with minx < maxx and miny < maxy"
            )
        geom = box(minx, miny, maxx, maxy)
    elif isinstance(aoi, dict):
        gtype = aoi.get("type")
        if gtype == "FeatureCollection":
            geoms = [
                shape(feat["geometry"])
                for feat in aoi.get("features", [])
                if feat.get("geometry") is not None
            ]
            geom = unary_union(geoms) if geoms else Polygon()
        elif gtype == "Feature":
            geom = (
                shape(aoi["geometry"]) if aoi.get("geometry") is not None else Polygon()
            )
        else:
            geom = shape(aoi)
    elif isinstance(aoi, (str, os.PathLike)):
        gdf = _read_vector_data(aoi)
        src_crs = gdf.crs
        geom = unary_union(
            [g for g in gdf.geometry if g is not None and not g.is_empty]
        )
    else:
        raise ValueError(
            f"Unsupported AOI type {type(aoi).__name__}. Expected bbox, Shapely "
            "geometry, GeoJSON dict, GeoDataFrame, or vector file path."
        )

    if (
        target_crs is not None
        and src_crs is not None
        and str(src_crs) != str(target_crs)
        and not geom.is_empty
    ):
        gdf_tmp = gpd.GeoDataFrame(geometry=[geom], crs=src_crs).to_crs(target_crs)
        geom = gdf_tmp.geometry.iloc[0]

    return geom


def _dominant_mask_class(mask_path: Union[str, os.PathLike]) -> int:
    """Return the dominant non-zero class ID in a label mask (or 0 if all background)."""
    try:
        with rasterio.open(mask_path) as src:
            arr = src.read(1)
            nodata = src.nodata
    except Exception:
        arr = np.asarray(Image.open(mask_path))
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        nodata = None

    valid = np.ones(arr.shape, dtype=bool)
    if nodata is not None:
        if isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata)):
            valid &= ~np.isnan(arr)
        else:
            valid &= arr != nodata
    if np.issubdtype(arr.dtype, np.floating):
        valid &= np.isfinite(arr)

    vals = arr[valid]
    if vals.size == 0:
        return 0
    nonzero = vals[vals != 0]
    target_vals = nonzero if nonzero.size > 0 else vals
    unique_vals, counts = np.unique(target_vals, return_counts=True)
    return int(unique_vals[int(np.argmax(counts))])


def _quadrant_train_count(n_total: int, r_train: float, r_eval: float) -> int:
    """Number of tiles in the train band for ``method="quadrant"``.

    Keeps at least one train tile when ``r_train > 0`` and leaves at least one
    tile for val/test when ``r_eval > 0`` and there are two or more tiles.
    """
    n_train = int(round(n_total * r_train)) if r_train > 0 else 0
    if r_train > 0 and n_train == 0 and n_total > 0:
        n_train = 1
    if r_eval > 0 and n_train >= n_total and n_total > 1:
        n_train = n_total - 1
    return n_train


def _quadrant_val_count(n_rest: int, val_frac: float) -> int:
    """Number of the remaining tiles that go to val when both val and test are used.

    Gives each of val and test at least one tile when two or more remain.
    """
    n_val = int(round(n_rest * val_frac))
    if n_val == 0 and n_rest > 1:
        n_val = 1
    elif n_val >= n_rest and n_rest > 1:
        n_val = n_rest - 1
    return n_val


def _assign_groups_by_quota(
    groups: List[Tuple[Any, List[int]]],
    split_ratios: Tuple[float, float, float],
    rng: np.random.Generator,
) -> Dict[str, List[int]]:
    """Assign spatial groups of tile indices to train/val/test matching target ratios."""
    split_names = ["train", "val", "test"]
    active = [
        (name, ratio) for name, ratio in zip(split_names, split_ratios) if ratio > 0
    ]
    assigned: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    if not groups or not active:
        return assigned

    order = rng.permutation(len(groups))
    shuffled_groups = [groups[i] for i in order]
    total_tiles = sum(len(indices) for _, indices in shuffled_groups)
    targets = {name: total_tiles * ratio for name, ratio in active}
    current = {name: 0 for name, _ in active}

    # First ensure every active split receives at least one group if enough groups exist
    remaining_groups = list(shuffled_groups)
    if len(remaining_groups) >= len(active):
        # Assign smallest groups to smallest-quota non-train splits first so ratios stay tight
        active_by_ratio = sorted(active, key=lambda x: x[1])
        for name, _ in active_by_ratio:
            _, idxs = remaining_groups.pop()
            assigned[name].extend(idxs)
            current[name] += len(idxs)

    for _, idxs in remaining_groups:
        # Pick the split with the largest relative deficit
        best_name = max(
            active,
            key=lambda pair: (
                (targets[pair[0]] - current[pair[0]]) / max(targets[pair[0]], 1e-9),
                pair[1],
            ),
        )[0]
        assigned[best_name].extend(idxs)
        current[best_name] += len(idxs)

    return assigned


def spatial_train_val_test_split(
    tile_paths: Any,
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    method: str = "block",
    block_size: Optional[Union[float, Tuple[float, float]]] = None,
    buffer_distance: float = 0.0,
    aoi_splits: Optional[Dict[str, Any]] = None,
    stratify_masks: Optional[Any] = None,
    seed: int = 42,
    bounds: Optional[Any] = None,
    crs: Optional[Any] = None,
    output_dir: Optional[Union[str, os.PathLike]] = None,
    copy_mode: str = "json",
) -> Dict[str, Any]:
    """Split geospatial tiles into leakage-free train, validation, and test sets.

    Extracts each tile's spatial footprint (from GeoTIFF metadata via
    ``rasterio``, or from explicit ``bounds`` dicts/GeoDataFrames), reprojects
    footprints into a common CRS when needed, partitions tiles spatially, and
    optionally enforces an exclusion buffer halo between splits so no tile in
    one split lies within ``buffer_distance`` of a tile in another split.

    Args:
        tile_paths: Sequence of tile file paths, sequence of dicts containing
            ``{"path": ..., "bounds": (minx, miny, maxx, maxy), "crs": ...}``,
            or a ``geopandas.GeoDataFrame`` of tile footprints.
        split_ratios: Tuple of ``(train, val, test)`` fractions summing to 1.0
            (non-negative; set ``test=0.0`` for a train/val split). Defaults to
            ``(0.7, 0.15, 0.15)``.
        method: Spatial splitting strategy:
            - ``"block"``: Regular spatial grid blocks assigned deterministically
              using ``seed`` (optionally class-stratified with ``stratify_masks``).
            - ``"quadrant"``: Contiguous spatial bands/quadrants (west band for
              train, east band split south/north for val and test).
            - ``"aoi"``: Explicit polygons/bboxes provided in ``aoi_splits``.
            Defaults to ``"block"``.
        block_size: Block width (scalar) or ``(block_x, block_y)`` in CRS units
            for ``method="block"``. When ``None``, automatically derived from
            the spatial extent and tile count.
        buffer_distance: Exclusion buffer halo in CRS units. When ``> 0``, any
            tile whose footprint lies within ``buffer_distance`` of a tile in a
            different split is excluded from the split and reported in
            ``"excluded"``, guaranteeing zero spatial leakage across boundaries.
            Defaults to ``0.0``.
        aoi_splits: Mapping ``{"train": geom, "val": geom, "test": geom}``
            required when ``method="aoi"``. Each value may be a bbox, Shapely
            geometry, GeoJSON dict, GeoDataFrame, or vector file path.
        stratify_masks: Optional label mask paths aligned with ``tile_paths``
            (sequence of same length, or dict mapping tile path or basename to
            mask path) for class-stratified spatial block assignment.
        seed: Random seed for deterministic block assignment. Defaults to ``42``.
        bounds: Optional explicit spatial bounds overriding raster metadata:
            a ``GeoDataFrame``, a sequence of ``(minx, miny, maxx, maxy)``
            tuples aligned with ``tile_paths``, or a dict mapping tile path to
            ``(minx, miny, maxx, maxy)``.
        crs: Optional target CRS for unifying mixed-CRS tiles. Defaults to the
            first non-None CRS found among inputs.
        output_dir: Optional directory where ``splits.json`` is written (and
            optionally tile files are copied or symlinked into ``train/``,
            ``val/``, ``test/`` subdirectories).
        copy_mode: Action when ``output_dir`` is given: ``"json"`` (write
            ``splits.json`` only), ``"copy"`` (also copy tile files), or
            ``"symlink"`` (also symlink tile files). Defaults to ``"json"``.

    Returns:
        dict: Dictionary with keys:
            - ``"train"``: List of tile paths assigned to training.
            - ``"val"``: List of tile paths assigned to validation.
            - ``"test"``: List of tile paths assigned to testing.
            - ``"excluded"``: List of tile paths excluded by ``buffer_distance``
              or outside all AOIs.
            - ``"metadata"``: Dict recording method, ratios, buffer distance,
              block size, seed, CRS, and per-split counts.

    Raises:
        ValueError: If parameters are invalid or footprints cannot be resolved.
    """
    import shutil
    import tempfile
    from rasterio.warp import transform_bounds

    if len(split_ratios) != 3:
        raise ValueError(
            f"split_ratios must contain 3 values (train, val, test), got {len(split_ratios)}"
        )
    if any(r < 0 for r in split_ratios):
        raise ValueError("split_ratios values must be non-negative")
    ratio_sum = float(sum(split_ratios))
    if ratio_sum <= 0 or abs(ratio_sum - 1.0) > 1e-3:
        raise ValueError(
            f"split_ratios must sum to 1.0, got {split_ratios} (sum={ratio_sum:.4f})"
        )
    norm_ratios = tuple(float(r) / ratio_sum for r in split_ratios)

    if buffer_distance < 0:
        raise ValueError(f"buffer_distance must be >= 0, got {buffer_distance}")

    method_norm = method.lower()
    if method_norm not in {"block", "quadrant", "aoi"}:
        raise ValueError(
            f"method must be 'block', 'quadrant', or 'aoi', got {method!r}"
        )
    if method_norm == "aoi" and not aoi_splits:
        raise ValueError("aoi_splits must be provided when method='aoi'")

    if copy_mode not in {"json", "copy", "symlink"}:
        raise ValueError(
            f"copy_mode must be 'json', 'copy', or 'symlink', got {copy_mode!r}"
        )

    # Extract per-tile records: (path_str, raw_geom_or_bounds, tile_crs)
    records: List[Dict[str, Any]] = []
    if isinstance(tile_paths, gpd.GeoDataFrame):
        gdf_in = tile_paths
        for idx, row in gdf_in.iterrows():
            path_val = str(row["path"]) if "path" in gdf_in.columns else str(idx)
            records.append(
                {
                    "path": path_val,
                    "geom": row.geometry,
                    "crs": gdf_in.crs,
                }
            )
    else:
        tile_list = list(tile_paths)
        for i, entry in enumerate(tile_list):
            tile_crs = None
            tile_geom = None
            if isinstance(entry, dict):
                path_val = str(entry["path"])
                tile_crs = entry.get("crs")
                if "geometry" in entry and entry["geometry"] is not None:
                    tile_geom = entry["geometry"]
                elif "bounds" in entry and entry["bounds"] is not None:
                    tile_geom = box(*entry["bounds"])
            else:
                path_val = os.fspath(entry)

            # Check explicit bounds argument
            if tile_geom is None and bounds is not None:
                if isinstance(bounds, gpd.GeoDataFrame):
                    tile_geom = bounds.geometry.iloc[i]
                    tile_crs = bounds.crs
                elif isinstance(bounds, dict):
                    b_val = bounds.get(path_val, bounds.get(os.path.basename(path_val)))
                    if b_val is not None:
                        tile_geom = box(*b_val) if len(b_val) == 4 else b_val
                else:
                    b_val = bounds[i]
                    tile_geom = box(*b_val) if len(b_val) == 4 else b_val

            if tile_geom is None:
                with rasterio.open(path_val) as src:
                    b = src.bounds
                    tile_geom = box(b.left, b.bottom, b.right, b.top)
                    tile_crs = src.crs

            records.append(
                {
                    "path": str(path_val),
                    "geom": tile_geom,
                    "crs": tile_crs,
                }
            )

    if not records:
        return {
            "train": [],
            "val": [],
            "test": [],
            "excluded": [],
            "metadata": {
                "method": method_norm,
                "split_ratios": norm_ratios,
                "buffer_distance": float(buffer_distance),
                "block_size": block_size,
                "seed": seed,
                "crs": str(crs) if crs is not None else None,
                "total_tiles": 0,
                "counts": {"train": 0, "val": 0, "test": 0, "excluded": 0},
                "stratified": stratify_masks is not None,
            },
        }

    # Resolve common CRS and reproject footprints if tiles have mixed CRSs
    common_crs = crs
    if common_crs is None:
        for rec in records:
            if rec["crs"] is not None:
                common_crs = rec["crs"]
                break

    for rec in records:
        if (
            common_crs is not None
            and rec["crs"] is not None
            and str(rec["crs"]) != str(common_crs)
        ):
            minx, miny, maxx, maxy = transform_bounds(
                rec["crs"], common_crs, *rec["geom"].bounds
            )
            rec["geom"] = box(minx, miny, maxx, maxy)
            rec["crs"] = common_crs

    # Optional stratification class per tile
    tile_classes: Optional[List[int]] = None
    if stratify_masks is not None:
        tile_classes = []
        if isinstance(stratify_masks, dict):
            for rec in records:
                p = rec["path"]
                mask_p = stratify_masks.get(p, stratify_masks.get(os.path.basename(p)))
                if mask_p is None:
                    raise ValueError(f"No stratification mask found for tile {p!r}")
                tile_classes.append(_dominant_mask_class(mask_p))
        else:
            mask_list = list(stratify_masks)
            if len(mask_list) != len(records):
                raise ValueError(
                    f"stratify_masks length ({len(mask_list)}) must match "
                    f"tile_paths length ({len(records)})"
                )
            for mask_p in mask_list:
                tile_classes.append(_dominant_mask_class(mask_p))

    rng = np.random.default_rng(seed)
    split_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    excluded_indices: List[int] = []
    resolved_block_size: Optional[Tuple[float, float]] = None

    if method_norm == "block":
        all_bounds = np.array([rec["geom"].bounds for rec in records], dtype=float)
        minx = float(all_bounds[:, 0].min())
        miny = float(all_bounds[:, 1].min())
        maxx = float(all_bounds[:, 2].max())
        maxy = float(all_bounds[:, 3].max())
        extent_x = maxx - minx
        extent_y = maxy - miny

        if block_size is not None:
            if isinstance(block_size, (tuple, list)):
                if len(block_size) != 2:
                    raise ValueError("block_size tuple must have length 2")
                bx, by = float(block_size[0]), float(block_size[1])
            else:
                bx = by = float(block_size)
            if bx <= 0 or by <= 0:
                raise ValueError(f"block_size must be positive, got {block_size}")
        else:
            n_tiles = len(records)
            if extent_x > 0 and extent_y > 0:
                n_axis = max(2, min(6, int(round(math.sqrt(max(n_tiles / 2.0, 4.0))))))
                bx = extent_x / n_axis
                by = extent_y / n_axis
            elif extent_x > 0:
                n_axis = max(2, min(6, n_tiles))
                bx = extent_x / n_axis
                by = 1.0
            elif extent_y > 0:
                n_axis = max(2, min(6, n_tiles))
                bx = 1.0
                by = extent_y / n_axis
            else:
                bx = by = 1.0

        resolved_block_size = (bx, by)

        blocks: Dict[Tuple[int, int], List[int]] = {}
        for i, rec in enumerate(records):
            centroid = rec["geom"].centroid
            cx = int(math.floor((centroid.x - minx) / bx)) if bx > 0 else 0
            cy = int(math.floor((centroid.y - miny) / by)) if by > 0 else 0
            blocks.setdefault((cx, cy), []).append(i)

        if tile_classes is not None:
            # Group blocks by dominant class in each block, then assign within each stratum
            strata: Dict[int, List[Tuple[Tuple[int, int], List[int]]]] = {}
            for block_id in sorted(blocks.keys()):
                idxs = blocks[block_id]
                class_counts = Counter(tile_classes[i] for i in idxs)
                dom_cls = class_counts.most_common(1)[0][0]
                strata.setdefault(dom_cls, []).append((block_id, idxs))

            for dom_cls in sorted(strata.keys()):
                stratum_assigned = _assign_groups_by_quota(
                    strata[dom_cls], norm_ratios, rng
                )
                for name in ("train", "val", "test"):
                    split_indices[name].extend(stratum_assigned[name])
        else:
            group_list = [(bid, blocks[bid]) for bid in sorted(blocks.keys())]
            split_indices = _assign_groups_by_quota(group_list, norm_ratios, rng)

    elif method_norm == "quadrant":
        centroids = [
            (rec["geom"].centroid.x, rec["geom"].centroid.y) for rec in records
        ]
        xs = np.array([c[0] for c in centroids], dtype=float)
        ys = np.array([c[1] for c in centroids], dtype=float)
        r_train, r_val, r_test = norm_ratios
        n_total = len(records)

        if np.ptp(xs) >= np.ptp(ys) and np.ptp(xs) > 0:
            # West-to-East for train, then split East South-to-North for val/test
            order_x = sorted(range(n_total), key=lambda i: (xs[i], ys[i]))
            n_train = _quadrant_train_count(n_total, r_train, r_val + r_test)
            split_indices["train"] = order_x[:n_train]
            east = order_x[n_train:]
            if r_val > 0 and r_test > 0 and east:
                east_sorted = (
                    sorted(east, key=lambda i: (ys[i], xs[i]))
                    if np.ptp(ys[east]) > 0
                    else east
                )
                n_val = _quadrant_val_count(len(east_sorted), r_val / (r_val + r_test))
                split_indices["val"] = east_sorted[:n_val]
                split_indices["test"] = east_sorted[n_val:]
            elif r_val > 0:
                split_indices["val"] = east
            elif r_test > 0:
                split_indices["test"] = east
        else:
            # South-to-North bands
            order_y = sorted(range(n_total), key=lambda i: (ys[i], xs[i]))
            n_train = _quadrant_train_count(n_total, r_train, r_val + r_test)
            split_indices["train"] = order_y[:n_train]
            rest = order_y[n_train:]
            if r_val > 0 and r_test > 0 and rest:
                n_val = _quadrant_val_count(len(rest), r_val / (r_val + r_test))
                split_indices["val"] = rest[:n_val]
                split_indices["test"] = rest[n_val:]
            elif r_val > 0:
                split_indices["val"] = rest
            elif r_test > 0:
                split_indices["test"] = rest

    elif method_norm == "aoi":
        valid_split_keys = {"train", "val", "test"}
        unknown_keys = set(aoi_splits.keys()) - valid_split_keys
        if unknown_keys:
            raise ValueError(
                f"aoi_splits contains invalid keys {sorted(unknown_keys)}; "
                f"expected subset of {sorted(valid_split_keys)}"
            )
        aoi_geoms = {
            name: _normalize_aoi_geometry(geom_spec, target_crs=common_crs)
            for name, geom_spec in aoi_splits.items()
            if geom_spec is not None
        }
        for i, rec in enumerate(records):
            t_geom = rec["geom"]
            best_split = None
            best_overlap = 0.0
            for name in ("train", "val", "test"):
                if name not in aoi_geoms:
                    continue
                inter = t_geom.intersection(aoi_geoms[name])
                if not inter.is_empty:
                    overlap = inter.area if inter.area > 0 else 1e-12
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_split = name
            if best_split is not None:
                split_indices[best_split].append(i)
            else:
                excluded_indices.append(i)

    # Enforce exclusion buffer halo between splits so zero spatial leakage occurs
    if buffer_distance > 0:
        from shapely.ops import unary_union

        # Step 1: Remove val tiles within buffer_distance of any test tile
        if split_indices["val"] and split_indices["test"]:
            test_union = unary_union(
                [records[i]["geom"] for i in split_indices["test"]]
            )
            kept_val: List[int] = []
            for idx in split_indices["val"]:
                if records[idx]["geom"].distance(test_union) < buffer_distance:
                    excluded_indices.append(idx)
                else:
                    kept_val.append(idx)
            split_indices["val"] = kept_val

        # Step 2: Remove train tiles within buffer_distance of any remaining val or test tile
        eval_indices = split_indices["val"] + split_indices["test"]
        if split_indices["train"] and eval_indices:
            eval_union = unary_union([records[i]["geom"] for i in eval_indices])
            kept_train: List[int] = []
            for idx in split_indices["train"]:
                if records[idx]["geom"].distance(eval_union) < buffer_distance:
                    excluded_indices.append(idx)
                else:
                    kept_train.append(idx)
            split_indices["train"] = kept_train

    # Preserve input order within each split
    train_paths = [records[i]["path"] for i in sorted(split_indices["train"])]
    val_paths = [records[i]["path"] for i in sorted(split_indices["val"])]
    test_paths = [records[i]["path"] for i in sorted(split_indices["test"])]
    excluded_paths = [records[i]["path"] for i in sorted(set(excluded_indices))]

    result: Dict[str, Any] = {
        "train": train_paths,
        "val": val_paths,
        "test": test_paths,
        "excluded": excluded_paths,
        "metadata": {
            "method": method_norm,
            "split_ratios": norm_ratios,
            "buffer_distance": float(buffer_distance),
            "block_size": resolved_block_size,
            "seed": seed,
            "crs": str(common_crs) if common_crs is not None else None,
            "total_tiles": len(records),
            "counts": {
                "train": len(train_paths),
                "val": len(val_paths),
                "test": len(test_paths),
                "excluded": len(excluded_paths),
            },
            "stratified": stratify_masks is not None,
        },
    }

    if output_dir is not None:
        out_root = os.fspath(output_dir)
        os.makedirs(out_root, exist_ok=True)
        splits_json_path = os.path.join(out_root, "splits.json")
        fd, tmp_json = tempfile.mkstemp(dir=out_root, prefix=".splits_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            os.replace(tmp_json, splits_json_path)
        except BaseException:
            if os.path.exists(tmp_json):
                with contextlib.suppress(OSError):
                    os.remove(tmp_json)
            raise

        if copy_mode in {"copy", "symlink"}:
            for split_name in ("train", "val", "test"):
                split_dir = os.path.join(out_root, split_name)
                os.makedirs(split_dir, exist_ok=True)
                for src_path in result[split_name]:
                    if not os.path.exists(src_path):
                        continue
                    dst_path = os.path.join(split_dir, os.path.basename(src_path))
                    if copy_mode == "copy":
                        shutil.copy2(src_path, dst_path)
                    else:
                        if os.path.lexists(dst_path):
                            os.remove(dst_path)
                        os.symlink(os.path.abspath(src_path), dst_path)

        result["metadata"]["splits_json"] = splits_json_path

    return result


def validate_training_dataset(
    images_dir: Union[str, os.PathLike],
    labels_dir: Optional[Union[str, os.PathLike]] = None,
    annotations_dir: Optional[Union[str, os.PathLike]] = None,
    annotation_format: Optional[str] = None,
    check_crs: bool = True,
    check_transform: bool = True,
    max_nodata_fraction: float = 0.5,
    sample_limit: Optional[int] = None,
    imbalance_ratio_threshold: float = 100.0,
    transform_tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """Audit a geospatial training dataset before training begins.

    Performs pre-flight checks on imagery tiles, optional raster segmentation
    masks, and optional object-detection annotations (PASCAL_VOC XML, COCO JSON,
    or YOLO TXT):

    - Image/mask filename pairing (missing masks and orphan masks).
    - Raster readability, ``(H, W)`` shape parity, CRS alignment, and affine
      transform alignment between paired images and masks.
    - NaN/Inf pixel detection and ``nodata`` pixel fractions per tile (flagging
      all-nodata tiles as errors and tiles exceeding ``max_nodata_fraction`` as
      warnings).
    - Class distribution and severe class imbalance detection across label
      masks, plus empty-label tile fraction.
    - Optional bounding-box integrity checks for PASCAL_VOC XML, COCO JSON, and
      YOLO TXT annotations (matching files/IDs, finite coordinates, non-zero
      area, and bounds within image dimensions).

    Args:
        images_dir: Directory containing training image tiles.
        labels_dir: Optional directory containing segmentation mask tiles.
        annotations_dir: Optional directory (or COCO JSON file path) containing
            object-detection annotations.
        annotation_format: Optional annotation format string (``"PASCAL_VOC"``,
            ``"COCO"``, or ``"YOLO"``). Auto-detected from ``annotations_dir``
            when ``None``.
        check_crs: Whether to verify CRS equality between paired image and mask
            rasters. Defaults to ``True``.
        check_transform: Whether to verify affine transform equality between
            paired image and mask rasters. Defaults to ``True``.
        max_nodata_fraction: Warning threshold for the fraction of nodata pixels
            in a tile (0.0 to 1.0). Defaults to ``0.5``.
        sample_limit: Optional maximum number of image tiles to inspect. When
            ``None``, all tiles are audited.
        imbalance_ratio_threshold: Maximum-to-minimum class pixel count ratio
            above which a class imbalance warning is emitted. Defaults to
            ``100.0``.
        transform_tolerance: Maximum allowed numeric difference between affine
            transform coefficients. Defaults to ``1e-6``.

    Returns:
        dict: Structured audit report with keys:
            - ``"valid"`` (bool): ``True`` if no errors were detected.
            - ``"summary"`` (dict): Aggregate counts and audit statistics.
            - ``"errors"`` (list): Blocking dataset errors.
            - ``"warnings"`` (list): Non-blocking quality warnings.
            - ``"class_distribution"`` (dict): Per-class pixel counts,
              fractions, and tile counts across label masks.
            - ``"per_tile_issues"`` (dict): Mapping from tile filename to its
              list of issues.
    """
    raster_exts = {".tif", ".tiff", ".img", ".jp2", ".png", ".jpg", ".jpeg"}
    errors: List[str] = []
    warnings_list: List[str] = []
    per_tile_issues: Dict[str, List[str]] = {}

    def _add_tile_issue(tile_name: str, msg: str, is_error: bool = True) -> None:
        per_tile_issues.setdefault(tile_name, []).append(msg)
        if is_error:
            errors.append(msg)
        else:
            warnings_list.append(msg)

    images_path = Path(images_dir)
    if not images_path.exists() or not images_path.is_dir():
        errors.append(f"Images directory does not exist: {images_dir}")
        return {
            "valid": False,
            "summary": {
                "num_images": 0,
                "num_checked_images": 0,
                "num_labels": 0,
                "missing_masks": 0,
                "orphan_masks": 0,
                "unreadable_files": 0,
                "shape_mismatches": 0,
                "crs_mismatches": 0,
                "transform_mismatches": 0,
                "nan_inf_tiles": 0,
                "high_nodata_tiles": 0,
                "all_nodata_tiles": 0,
                "empty_label_tiles": 0,
                "empty_label_fraction": 0.0,
                "annotation_format": annotation_format,
                "num_annotations_checked": 0,
                "invalid_annotations": 0,
                "num_errors": len(errors),
                "num_warnings": 0,
            },
            "errors": errors,
            "warnings": warnings_list,
            "class_distribution": {},
            "per_tile_issues": per_tile_issues,
        }

    image_files = sorted(
        p
        for p in images_path.iterdir()
        if p.is_file() and p.suffix.lower() in raster_exts
    )
    if not image_files:
        errors.append(f"No image files found in {images_dir}")

    checked_images = (
        image_files[:sample_limit]
        if sample_limit is not None and sample_limit > 0
        else image_files
    )

    # Index label files by stem
    label_map: Dict[str, Path] = {}
    num_labels = 0
    missing_masks = 0
    orphan_masks = 0
    if labels_dir is not None:
        labels_path = Path(labels_dir)
        if not labels_path.exists() or not labels_path.is_dir():
            errors.append(f"Labels directory does not exist: {labels_dir}")
        else:
            label_files = sorted(
                p
                for p in labels_path.iterdir()
                if p.is_file() and p.suffix.lower() in raster_exts
            )
            num_labels = len(label_files)
            for lf in label_files:
                label_map[lf.stem] = lf

            all_image_stems = {p.stem for p in image_files}
            for stem, lf in label_map.items():
                if stem not in all_image_stems:
                    orphan_masks += 1
                    _add_tile_issue(
                        lf.name,
                        f"Orphan mask '{lf.name}' has no matching image in {images_dir}",
                        is_error=False,
                    )

    unreadable_files = 0
    shape_mismatches = 0
    crs_mismatches = 0
    transform_mismatches = 0
    nan_inf_tiles = 0
    high_nodata_tiles = 0
    all_nodata_tiles = 0
    empty_label_tiles = 0
    checked_label_tiles = 0

    class_pixel_counts: Counter = Counter()
    class_tile_counts: Counter = Counter()
    image_dims_by_name: Dict[str, Tuple[int, int]] = {}
    image_dims_by_stem: Dict[str, Tuple[int, int]] = {}

    def _read_raster_or_image(
        path: Path,
    ) -> Tuple[np.ndarray, Any, Any, Optional[float]]:
        try:
            with rasterio.open(path) as src:
                arr = src.read()
                return arr, src.crs, src.transform, src.nodata
        except Exception:
            with Image.open(path) as pil_img:
                arr = np.asarray(pil_img)
                if arr.ndim == 2:
                    arr = arr[np.newaxis, :, :]
                elif arr.ndim == 3:
                    arr = np.transpose(arr, (2, 0, 1))
                return arr, None, None, None

    def _nodata_fraction(arr: np.ndarray, nodata_val: Optional[float]) -> float:
        if nodata_val is None or arr.size == 0:
            return 0.0
        if isinstance(nodata_val, (float, np.floating)) and math.isnan(
            float(nodata_val)
        ):
            mask = np.all(np.isnan(arr), axis=0)
        else:
            mask = np.all(arr == nodata_val, axis=0)
        return float(mask.mean())

    for img_path in checked_images:
        tile_name = img_path.name
        try:
            img_arr, img_crs, img_transform, img_nodata = _read_raster_or_image(
                img_path
            )
        except Exception as exc:
            unreadable_files += 1
            _add_tile_issue(
                tile_name,
                f"Unreadable image '{tile_name}': {exc}",
                is_error=True,
            )
            continue

        img_h, img_w = int(img_arr.shape[-2]), int(img_arr.shape[-1])
        image_dims_by_name[tile_name] = (img_w, img_h)
        image_dims_by_stem[img_path.stem] = (img_w, img_h)

        # Check NaN/Inf in image (excluding explicit NaN nodata)
        if np.issubdtype(img_arr.dtype, np.floating):
            is_nan_nodata = img_nodata is not None and math.isnan(float(img_nodata))
            has_inf = bool(np.isinf(img_arr).any())
            has_unexpected_nan = bool(np.isnan(img_arr).any()) and not is_nan_nodata
            if has_inf or has_unexpected_nan:
                nan_inf_tiles += 1
                bad_frac = float((~np.isfinite(img_arr)).mean())
                _add_tile_issue(
                    tile_name,
                    f"Image '{tile_name}' contains NaN/Inf values ({bad_frac:.2%} of pixels)",
                    is_error=True,
                )

        # Check nodata fraction
        nd_frac = _nodata_fraction(img_arr, img_nodata)
        if nd_frac >= 1.0 - 1e-12:
            all_nodata_tiles += 1
            _add_tile_issue(
                tile_name,
                f"Image '{tile_name}' is 100% nodata",
                is_error=True,
            )
        elif nd_frac > max_nodata_fraction:
            high_nodata_tiles += 1
            _add_tile_issue(
                tile_name,
                f"Image '{tile_name}' has high nodata fraction ({nd_frac:.2%} > {max_nodata_fraction:.2%})",
                is_error=False,
            )

        # Check paired label mask
        if labels_dir is not None and Path(labels_dir).is_dir():
            lbl_path = label_map.get(img_path.stem)
            if lbl_path is None:
                missing_masks += 1
                _add_tile_issue(
                    tile_name,
                    f"Missing mask for image '{tile_name}'",
                    is_error=True,
                )
                continue

            try:
                lbl_arr, lbl_crs, lbl_transform, lbl_nodata = _read_raster_or_image(
                    lbl_path
                )
            except Exception as exc:
                unreadable_files += 1
                _add_tile_issue(
                    tile_name,
                    f"Unreadable mask '{lbl_path.name}': {exc}",
                    is_error=True,
                )
                continue

            checked_label_tiles += 1
            lbl_h, lbl_w = int(lbl_arr.shape[-2]), int(lbl_arr.shape[-1])
            if (lbl_h, lbl_w) != (img_h, img_w):
                shape_mismatches += 1
                _add_tile_issue(
                    tile_name,
                    f"Shape mismatch for '{tile_name}': image ({img_h}, {img_w}) vs mask ({lbl_h}, {lbl_w})",
                    is_error=True,
                )

            if check_crs and (img_crs is not None or lbl_crs is not None):
                if img_crs != lbl_crs:
                    crs_mismatches += 1
                    _add_tile_issue(
                        tile_name,
                        f"CRS mismatch for '{tile_name}': image ({img_crs}) vs mask ({lbl_crs})",
                        is_error=True,
                    )

            if check_transform and (
                img_transform is not None and lbl_transform is not None
            ):
                diffs = [
                    abs(float(a) - float(b))
                    for a, b in zip(tuple(img_transform)[:6], tuple(lbl_transform)[:6])
                ]
                if max(diffs) > transform_tolerance:
                    transform_mismatches += 1
                    _add_tile_issue(
                        tile_name,
                        f"Transform mismatch for '{tile_name}': max diff {max(diffs):.2e} > {transform_tolerance:.2e}",
                        is_error=True,
                    )

            # Label NaN/Inf and class distribution
            lbl_2d = lbl_arr[0]
            valid_lbl = np.ones(lbl_2d.shape, dtype=bool)
            if np.issubdtype(lbl_2d.dtype, np.floating):
                is_lbl_nan_nodata = lbl_nodata is not None and math.isnan(
                    float(lbl_nodata)
                )
                if np.isinf(lbl_2d).any() or (
                    np.isnan(lbl_2d).any() and not is_lbl_nan_nodata
                ):
                    nan_inf_tiles += 1
                    _add_tile_issue(
                        tile_name,
                        f"Mask '{lbl_path.name}' contains NaN/Inf values",
                        is_error=True,
                    )
                valid_lbl &= np.isfinite(lbl_2d)
            if lbl_nodata is not None and not (
                isinstance(lbl_nodata, (float, np.floating))
                and math.isnan(float(lbl_nodata))
            ):
                valid_lbl &= lbl_2d != lbl_nodata

            valid_pixels = lbl_2d[valid_lbl]
            if valid_pixels.size == 0 or np.all(valid_pixels == 0):
                empty_label_tiles += 1

            if valid_pixels.size > 0:
                uvals, ucounts = np.unique(valid_pixels, return_counts=True)
                for uv, uc in zip(uvals, ucounts):
                    key = int(uv) if float(uv).is_integer() else float(uv)
                    class_pixel_counts[key] += int(uc)
                    class_tile_counts[key] += 1

    # Class distribution and imbalance checks
    class_distribution: Dict[Any, Dict[str, Any]] = {}
    total_label_pixels = sum(class_pixel_counts.values())
    if total_label_pixels > 0:
        for cls_id, px_count in sorted(class_pixel_counts.items(), key=lambda x: x[0]):
            class_distribution[cls_id] = {
                "pixel_count": int(px_count),
                "fraction": float(px_count / total_label_pixels),
                "tile_count": int(class_tile_counts[cls_id]),
            }
        if len(class_pixel_counts) == 1:
            only_cls = next(iter(class_pixel_counts.keys()))
            warnings_list.append(
                f"Only a single class ({only_cls}) was found across all label masks."
            )
        else:
            max_cls, max_cnt = max(class_pixel_counts.items(), key=lambda x: x[1])
            min_cls, min_cnt = min(class_pixel_counts.items(), key=lambda x: x[1])
            if min_cnt > 0:
                ratio = max_cnt / min_cnt
                if ratio >= imbalance_ratio_threshold:
                    warnings_list.append(
                        f"Severe class imbalance detected: class {max_cls} has {ratio:.1f}x "
                        f"more pixels than class {min_cls} ({max_cnt} vs {min_cnt})."
                    )

    empty_label_fraction = (
        float(empty_label_tiles / checked_label_tiles)
        if checked_label_tiles > 0
        else 0.0
    )
    if checked_label_tiles > 0 and empty_label_fraction > 0.5:
        warnings_list.append(
            f"High fraction of empty-label tiles: {empty_label_tiles}/{checked_label_tiles} "
            f"({empty_label_fraction:.1%}) contain only background pixels."
        )

    # Optional object-detection annotation integrity checks
    detected_format = annotation_format.upper() if annotation_format else None
    if detected_format in {"VOC", "XML"}:
        detected_format = "PASCAL_VOC"
    num_annotations_checked = 0
    invalid_annotations = 0

    if annotations_dir is not None:
        ann_path = Path(annotations_dir)
        if not ann_path.exists():
            errors.append(f"Annotations path does not exist: {annotations_dir}")
        else:
            if detected_format is None:
                if ann_path.is_file() and ann_path.suffix.lower() == ".json":
                    detected_format = "COCO"
                elif ann_path.is_dir():
                    if any(ann_path.glob("*.json")):
                        detected_format = "COCO"
                    elif any(ann_path.glob("*.xml")):
                        detected_format = "PASCAL_VOC"
                    elif any(ann_path.glob("*.txt")):
                        detected_format = "YOLO"

            if detected_format == "PASCAL_VOC":
                xml_files = (
                    sorted(ann_path.glob("*.xml")) if ann_path.is_dir() else [ann_path]
                )
                for xml_file in xml_files:
                    try:
                        tree = ET.parse(xml_file)
                        root = tree.getroot()
                    except Exception as exc:
                        invalid_annotations += 1
                        _add_tile_issue(
                            xml_file.name,
                            f"Invalid PASCAL_VOC XML '{xml_file.name}': {exc}",
                            is_error=True,
                        )
                        continue

                    fname_el = root.find("filename")
                    fname = (
                        fname_el.text.strip()
                        if fname_el is not None and fname_el.text
                        else ""
                    )
                    dims = image_dims_by_name.get(fname) or image_dims_by_stem.get(
                        xml_file.stem
                    )
                    if dims is None:
                        _add_tile_issue(
                            xml_file.name,
                            f"PASCAL_VOC annotation '{xml_file.name}' has no matching image in {images_dir}",
                            is_error=True,
                        )
                        invalid_annotations += 1
                    size_el = root.find("size")
                    img_w = dims[0] if dims else None
                    img_h = dims[1] if dims else None
                    if size_el is not None:
                        w_el = size_el.find("width")
                        h_el = size_el.find("height")
                        if (
                            w_el is not None
                            and h_el is not None
                            and w_el.text
                            and h_el.text
                        ):
                            try:
                                xml_w, xml_h = float(w_el.text), float(h_el.text)
                                if img_w is None:
                                    img_w, img_h = int(xml_w), int(xml_h)
                                elif int(xml_w) != img_w or int(xml_h) != img_h:
                                    _add_tile_issue(
                                        xml_file.name,
                                        f"PASCAL_VOC size mismatch in '{xml_file.name}': "
                                        f"XML ({int(xml_w)}x{int(xml_h)}) vs image ({img_w}x{img_h})",
                                        is_error=True,
                                    )
                            except ValueError:
                                pass

                    for obj in root.findall("object"):
                        num_annotations_checked += 1
                        bbox_el = obj.find("bndbox")
                        if bbox_el is None:
                            invalid_annotations += 1
                            _add_tile_issue(
                                xml_file.name,
                                f"Missing <bndbox> in '{xml_file.name}'",
                                is_error=True,
                            )
                            continue
                        try:
                            xmin = float(bbox_el.findtext("xmin", "nan"))
                            ymin = float(bbox_el.findtext("ymin", "nan"))
                            xmax = float(bbox_el.findtext("xmax", "nan"))
                            ymax = float(bbox_el.findtext("ymax", "nan"))
                        except ValueError:
                            xmin = ymin = xmax = ymax = float("nan")

                        coords = (xmin, ymin, xmax, ymax)
                        if not all(math.isfinite(v) for v in coords):
                            invalid_annotations += 1
                            _add_tile_issue(
                                xml_file.name,
                                f"Non-finite bounding box {coords} in '{xml_file.name}'",
                                is_error=True,
                            )
                            continue
                        if xmax <= xmin or ymax <= ymin:
                            invalid_annotations += 1
                            _add_tile_issue(
                                xml_file.name,
                                f"Non-positive area bounding box {coords} in '{xml_file.name}'",
                                is_error=True,
                            )
                            continue
                        if (
                            xmin < 0
                            or ymin < 0
                            or (img_w is not None and (xmax > img_w or ymax > img_h))
                        ):
                            invalid_annotations += 1
                            _add_tile_issue(
                                xml_file.name,
                                f"Out-of-bounds box {coords} in '{xml_file.name}' for image {img_w}x{img_h}",
                                is_error=True,
                            )

            elif detected_format == "COCO":
                json_files = (
                    [ann_path]
                    if ann_path.is_file()
                    else sorted(ann_path.glob("*.json"))
                )
                for json_file in json_files:
                    try:
                        with open(json_file, "r", encoding="utf-8") as f:
                            coco_data = json.load(f)
                    except Exception as exc:
                        invalid_annotations += 1
                        _add_tile_issue(
                            json_file.name,
                            f"Invalid COCO JSON '{json_file.name}': {exc}",
                            is_error=True,
                        )
                        continue

                    for req_key in ("images", "annotations", "categories"):
                        if req_key not in coco_data:
                            invalid_annotations += 1
                            _add_tile_issue(
                                json_file.name,
                                f"COCO file '{json_file.name}' missing required key '{req_key}'",
                                is_error=True,
                            )

                    cat_ids = {
                        c.get("id")
                        for c in coco_data.get("categories", [])
                        if isinstance(c, dict)
                    }
                    coco_imgs: Dict[Any, Dict[str, Any]] = {}
                    for img_entry in coco_data.get("images", []):
                        img_id = img_entry.get("id")
                        coco_imgs[img_id] = img_entry
                        fname = os.path.basename(str(img_entry.get("file_name", "")))
                        if fname and fname not in image_dims_by_name:
                            invalid_annotations += 1
                            _add_tile_issue(
                                fname,
                                f"COCO image '{fname}' (id={img_id}) not found in {images_dir}",
                                is_error=True,
                            )

                    for ann in coco_data.get("annotations", []):
                        num_annotations_checked += 1
                        img_id = ann.get("image_id")
                        cat_id = ann.get("category_id")
                        bbox = ann.get("bbox")
                        if img_id not in coco_imgs:
                            invalid_annotations += 1
                            _add_tile_issue(
                                json_file.name,
                                f"COCO annotation id={ann.get('id')} references unknown image_id={img_id}",
                                is_error=True,
                            )
                            continue
                        if cat_ids and cat_id not in cat_ids:
                            invalid_annotations += 1
                            _add_tile_issue(
                                json_file.name,
                                f"COCO annotation id={ann.get('id')} references unknown category_id={cat_id}",
                                is_error=True,
                            )
                        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                            invalid_annotations += 1
                            _add_tile_issue(
                                json_file.name,
                                f"COCO annotation id={ann.get('id')} has malformed bbox {bbox!r}",
                                is_error=True,
                            )
                            continue
                        try:
                            x, y, bw, bh = (float(v) for v in bbox)
                        except (TypeError, ValueError):
                            x = y = bw = bh = float("nan")
                        if not all(math.isfinite(v) for v in (x, y, bw, bh)):
                            invalid_annotations += 1
                            _add_tile_issue(
                                json_file.name,
                                f"COCO annotation id={ann.get('id')} has non-finite bbox {bbox!r}",
                                is_error=True,
                            )
                            continue
                        if bw <= 0 or bh <= 0:
                            invalid_annotations += 1
                            _add_tile_issue(
                                json_file.name,
                                f"COCO annotation id={ann.get('id')} has non-positive area bbox {bbox!r}",
                                is_error=True,
                            )
                            continue
                        img_meta = coco_imgs[img_id]
                        fname = os.path.basename(str(img_meta.get("file_name", "")))
                        img_w, img_h = image_dims_by_name.get(
                            fname,
                            (img_meta.get("width"), img_meta.get("height")),
                        )
                        if (
                            x < 0
                            or y < 0
                            or (
                                img_w is not None
                                and img_h is not None
                                and (
                                    x + bw > float(img_w) + 1e-6
                                    or y + bh > float(img_h) + 1e-6
                                )
                            )
                        ):
                            invalid_annotations += 1
                            _add_tile_issue(
                                fname or json_file.name,
                                f"COCO annotation id={ann.get('id')} bbox {bbox!r} exceeds image bounds ({img_w}x{img_h})",
                                is_error=True,
                            )

            elif detected_format == "YOLO":
                txt_files = sorted(
                    p
                    for p in (
                        ann_path.glob("*.txt") if ann_path.is_dir() else [ann_path]
                    )
                    if p.name.lower() != "classes.txt"
                )
                for txt_file in txt_files:
                    if txt_file.stem not in image_dims_by_stem:
                        invalid_annotations += 1
                        _add_tile_issue(
                            txt_file.name,
                            f"YOLO annotation '{txt_file.name}' has no matching image in {images_dir}",
                            is_error=True,
                        )
                    try:
                        lines = txt_file.read_text(encoding="utf-8").splitlines()
                    except Exception as exc:
                        invalid_annotations += 1
                        _add_tile_issue(
                            txt_file.name,
                            f"Unreadable YOLO annotation '{txt_file.name}': {exc}",
                            is_error=True,
                        )
                        continue
                    for line_no, raw_line in enumerate(lines, start=1):
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        num_annotations_checked += 1
                        parts = stripped.split()
                        if len(parts) < 5:
                            invalid_annotations += 1
                            _add_tile_issue(
                                txt_file.name,
                                f"YOLO line {line_no} in '{txt_file.name}' has fewer than 5 fields",
                                is_error=True,
                            )
                            continue
                        try:
                            cls_id = int(parts[0])
                            xc, yc, bw, bh = (float(p) for p in parts[1:5])
                        except ValueError:
                            invalid_annotations += 1
                            _add_tile_issue(
                                txt_file.name,
                                f"YOLO line {line_no} in '{txt_file.name}' has non-numeric values",
                                is_error=True,
                            )
                            continue
                        if cls_id < 0 or not all(
                            math.isfinite(v) for v in (xc, yc, bw, bh)
                        ):
                            invalid_annotations += 1
                            _add_tile_issue(
                                txt_file.name,
                                f"YOLO line {line_no} in '{txt_file.name}' has invalid class or non-finite coords",
                                is_error=True,
                            )
                            continue
                        if bw <= 0 or bh <= 0:
                            invalid_annotations += 1
                            _add_tile_issue(
                                txt_file.name,
                                f"YOLO line {line_no} in '{txt_file.name}' has non-positive width/height",
                                is_error=True,
                            )
                            continue
                        if not (
                            0.0 <= xc <= 1.0
                            and 0.0 <= yc <= 1.0
                            and bw <= 1.0
                            and bh <= 1.0
                            and xc - bw / 2.0 >= -1e-5
                            and yc - bh / 2.0 >= -1e-5
                            and xc + bw / 2.0 <= 1.0 + 1e-5
                            and yc + bh / 2.0 <= 1.0 + 1e-5
                        ):
                            invalid_annotations += 1
                            _add_tile_issue(
                                txt_file.name,
                                f"YOLO line {line_no} in '{txt_file.name}' box {(xc, yc, bw, bh)} is outside [0, 1]",
                                is_error=True,
                            )
            else:
                errors.append(
                    f"Unsupported or undetectable annotation format: {annotation_format!r}"
                )

    summary = {
        "num_images": len(image_files),
        "num_checked_images": len(checked_images),
        "num_labels": num_labels,
        "missing_masks": missing_masks,
        "orphan_masks": orphan_masks,
        "unreadable_files": unreadable_files,
        "shape_mismatches": shape_mismatches,
        "crs_mismatches": crs_mismatches,
        "transform_mismatches": transform_mismatches,
        "nan_inf_tiles": nan_inf_tiles,
        "high_nodata_tiles": high_nodata_tiles,
        "all_nodata_tiles": all_nodata_tiles,
        "empty_label_tiles": empty_label_tiles,
        "empty_label_fraction": empty_label_fraction,
        "annotation_format": detected_format,
        "num_annotations_checked": num_annotations_checked,
        "invalid_annotations": invalid_annotations,
        "num_errors": len(errors),
        "num_warnings": len(warnings_list),
    }

    return {
        "valid": len(errors) == 0,
        "summary": summary,
        "errors": errors,
        "warnings": warnings_list,
        "class_distribution": class_distribution,
        "per_tile_issues": per_tile_issues,
    }
