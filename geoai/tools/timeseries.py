"""
Time-series analysis utilities for multi-temporal satellite imagery.

This module provides functions for temporal compositing, spectral index
time-series computation, bi-temporal change detection, and temporal
statistics on aligned raster stacks. It works with GeoTIFF files on disk
using numpy and rasterio, and optionally integrates with OmniCloudMask
for cloud-aware compositing.

Supports Sentinel-2, Landsat, NAIP, and any other GeoTIFF-based imagery
with consistent spatial reference and resolution.
"""

from contextlib import ExitStack
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)

import numpy as np

from .._raster_profile import _use_geotiff_driver

try:
    import rasterio

    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False


# Supported compositing methods
COMPOSITE_METHODS = ("median", "mean", "min", "max", "medoid")

# Supported spectral indices
SPECTRAL_INDICES = {
    "NDVI": {"formula": "(NIR - RED) / (NIR + RED)", "bands": ("nir", "red")},
    "NDWI": {"formula": "(GREEN - NIR) / (GREEN + NIR)", "bands": ("green", "nir")},
    "NDBI": {
        "formula": "(SWIR1 - NIR) / (SWIR1 + NIR)",
        "bands": ("swir1", "nir"),
    },
    "EVI": {
        "formula": "2.5 * (NIR - RED) / (NIR + 6*RED - 7.5*BLUE + 1)",
        "bands": ("nir", "red", "blue"),
    },
    "SAVI": {
        "formula": "1.5 * (NIR - RED) / (NIR + RED + 0.5)",
        "bands": ("nir", "red"),
    },
    "MNDWI": {
        "formula": "(GREEN - SWIR1) / (GREEN + SWIR1)",
        "bands": ("green", "swir1"),
    },
}

# Supported change detection methods
CHANGE_METHODS = ("difference", "ratio", "normalized_difference")

# Supported temporal interpolation methods
INTERPOLATION_METHODS = ("linear", "nearest")
_INTERPOLATE_WINDOW_SIZE = 1024

# Supported temporal statistics
TEMPORAL_STATISTICS = ("mean", "std", "min", "max", "range", "count", "median")

# Common satellite filename date patterns
SENTINEL2_DATE_PATTERN = r"(\d{8})T\d{6}"
LANDSAT_DATE_PATTERN = r"_(\d{8})_"
GENERIC_DATE_PATTERN = r"(\d{4}[-_]?\d{2}[-_]?\d{2})"


def check_rasterio_available():
    """Check if rasterio is installed.

    Raises:
        ImportError: If rasterio is not installed.
    """
    if not RASTERIO_AVAILABLE:
        raise ImportError(
            "rasterio is required for time-series raster operations. "
            "Please install it with: pip install rasterio"
        )


def _nodata_mask(arr: np.ndarray, nodata: Optional[float]) -> np.ndarray:
    """Return a boolean mask where elements of *arr* equal *nodata*.

    Correctly handles ``NaN`` nodata values using :func:`numpy.isnan`.
    """
    if nodata is None:
        return np.zeros(arr.shape, dtype=bool)
    if isinstance(nodata, (float, np.floating)) and np.isnan(nodata):
        return np.isnan(arr)
    return arr == nodata


def _scene_nodata(
    src: Any, nodata: Optional[float], default: Optional[float]
) -> Optional[float]:
    """Return the NoData value that applies to one open scene.

    An explicit *nodata* wins. Otherwise the scene's own NoData tag is used,
    and an untagged scene falls back to *default* (the first input's tag).
    """
    if nodata is not None:
        return nodata
    return default if src.nodata is None else src.nodata


def extract_dates_from_filenames(
    input_paths: List[str],
    date_pattern: Optional[str] = None,
    date_format: str = "%Y%m%d",
) -> List[Optional[datetime]]:
    """Extract dates from raster filenames using a regex pattern.

    Parses the filename (not the full path) of each input file to extract
    a date string, then converts it to a datetime object.

    Args:
        input_paths (list of str): Paths to raster files.
        date_pattern (str, optional): Regex pattern with one capture group
            that matches the date portion of the filename. If None, tries
            common satellite naming conventions in order:
            1. Sentinel-2: ``(\\d{8})T\\d{6}``
            2. Landsat: ``_(\\d{8})_``
            3. Generic: ``(\\d{4}[-_]?\\d{2}[-_]?\\d{2})``
            Defaults to None.
        date_format (str): strptime format string for parsing the captured
            date string. Defaults to '%Y%m%d'. Common alternatives:
            '%Y-%m-%d' for dates like '2023-01-15',
            '%Y_%m_%d' for dates like '2023_01_15'.

    Returns:
        list of datetime or None: Parsed datetime objects for each file.
            Returns None for files where no date could be extracted.

    Raises:
        ValueError: If date_pattern is provided but contains no capture
            group.

    Example:
        >>> from geoai.tools.timeseries import extract_dates_from_filenames
        >>> files = [
        ...     "S2A_MSIL2A_20230115T101301_N0509.tif",
        ...     "S2A_MSIL2A_20230315T101301_N0509.tif",
        ... ]
        >>> dates = extract_dates_from_filenames(files)
        >>> print(dates[0].strftime('%Y-%m-%d'))
        '2023-01-15'
    """
    if date_pattern is not None:
        compiled = re.compile(date_pattern)
        if compiled.groups < 1:
            raise ValueError(
                f"date_pattern must contain at least one capture group, "
                f"got: '{date_pattern}'"
            )

    auto_patterns = [
        (SENTINEL2_DATE_PATTERN, "%Y%m%d"),
        (LANDSAT_DATE_PATTERN, "%Y%m%d"),
        (GENERIC_DATE_PATTERN, None),  # format determined dynamically
    ]

    results = []
    for path in input_paths:
        basename = os.path.basename(path)
        parsed_date = None

        if date_pattern is not None:
            match = re.search(date_pattern, basename)
            if match:
                date_str = match.group(1)
                try:
                    parsed_date = datetime.strptime(date_str, date_format)
                except ValueError:
                    parsed_date = None
        else:
            # Try each auto-detection pattern
            for pattern, auto_fmt in auto_patterns:
                match = re.search(pattern, basename)
                if match:
                    date_str = match.group(1)
                    # For generic pattern, strip separators and use %Y%m%d
                    if auto_fmt is None:
                        cleaned = date_str.replace("-", "").replace("_", "")
                        fmt = "%Y%m%d"
                    else:
                        cleaned = date_str
                        fmt = auto_fmt
                    try:
                        parsed_date = datetime.strptime(cleaned, fmt)
                        break
                    except ValueError:
                        continue

        results.append(parsed_date)

    return results


def sort_by_date(
    input_paths: List[str],
    dates: Optional[List[Optional[datetime]]] = None,
    date_pattern: Optional[str] = None,
    date_format: str = "%Y%m%d",
) -> Tuple[List[str], List[datetime]]:
    """Sort file paths chronologically by date.

    If dates are not provided, extracts them from filenames using
    ``extract_dates_from_filenames()``.

    Args:
        input_paths (list of str): Paths to raster files.
        dates (list of datetime, optional): Pre-computed dates for each
            file. Must be the same length as input_paths. Files with
            None dates are placed at the end. Defaults to None.
        date_pattern (str, optional): Regex pattern for date extraction
            (passed to extract_dates_from_filenames if dates is None).
            Defaults to None.
        date_format (str): Date format string (passed to
            extract_dates_from_filenames if dates is None).
            Defaults to '%Y%m%d'.

    Returns:
        tuple: A tuple of (sorted_paths, sorted_dates) where:
            - sorted_paths (list of str): File paths sorted chronologically.
            - sorted_dates (list of datetime): Corresponding dates, sorted.

    Raises:
        ValueError: If dates is provided but has different length
            than input_paths.
        ValueError: If no dates could be extracted from any filename.

    Example:
        >>> from geoai.tools.timeseries import sort_by_date
        >>> files = ["scene_20230601.tif", "scene_20230101.tif", "scene_20230315.tif"]
        >>> sorted_files, sorted_dates = sort_by_date(files)
        >>> print([os.path.basename(f) for f in sorted_files])
        ['scene_20230101.tif', 'scene_20230315.tif', 'scene_20230601.tif']
    """
    if dates is None:
        dates = extract_dates_from_filenames(input_paths, date_pattern, date_format)
    elif len(dates) != len(input_paths):
        raise ValueError(
            f"Length of dates ({len(dates)}) must match length of "
            f"input_paths ({len(input_paths)})"
        )

    # Separate valid and None dates
    valid_pairs = []
    none_pairs = []
    for path, date in zip(input_paths, dates):
        if date is not None:
            valid_pairs.append((path, date))
        else:
            none_pairs.append((path, date))

    if not valid_pairs:
        raise ValueError(
            "No dates could be extracted from any filename. "
            "Provide dates explicitly or check the date_pattern."
        )

    # Sort valid pairs by date
    valid_pairs.sort(key=lambda x: x[1])

    # Combine: valid first, then None-dated at the end
    all_pairs = valid_pairs + none_pairs
    sorted_paths = [p for p, _ in all_pairs]
    sorted_dates = [d for _, d in all_pairs]

    return sorted_paths, sorted_dates


def validate_temporal_stack(
    input_paths: List[str],
    tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """Validate that raster files are compatible for temporal stacking.

    Checks that all rasters share the same CRS, pixel resolution, dimensions
    (width and height), and spatial bounds. Returns metadata from the
    reference (first) raster if validation passes.

    Args:
        input_paths (list of str): Paths to GeoTIFF files to validate.
        tolerance (float): Tolerance for floating-point comparison of
            resolution and bounds. Defaults to 1e-6.

    Returns:
        dict: Reference metadata dictionary containing:
            - crs: The coordinate reference system (rasterio.crs.CRS).
            - width: Raster width in pixels (int).
            - height: Raster height in pixels (int).
            - transform: Affine transform (rasterio.transform.Affine).
            - bounds: Bounding box as (left, bottom, right, top).
            - resolution: Pixel size as (x_res, y_res).
            - count: Number of bands in the reference raster (int).
            - dtype: Data type of the reference raster (str).
            - num_files: Number of files validated (int).

    Raises:
        ImportError: If rasterio is not installed.
        ValueError: If fewer than 2 files are provided.
        ValueError: If any file does not exist.
        ValueError: If CRS, resolution, dimensions, or bounds differ
            between any file and the reference.

    Example:
        >>> from geoai.tools.timeseries import validate_temporal_stack
        >>> info = validate_temporal_stack([
        ...     "scene_2023_01.tif",
        ...     "scene_2023_06.tif",
        ...     "scene_2023_09.tif",
        ... ])
        >>> print(f"Stack: {info['num_files']} files, "
        ...       f"{info['width']}x{info['height']} pixels")
    """
    check_rasterio_available()

    if len(input_paths) < 2:
        raise ValueError(
            f"At least 2 files are required for temporal stacking, "
            f"got {len(input_paths)}"
        )

    for path in input_paths:
        if not os.path.exists(path):
            raise ValueError(f"File does not exist: {path}")

    # Read reference metadata from the first file
    with rasterio.open(input_paths[0]) as ref:
        ref_crs = ref.crs
        ref_width = ref.width
        ref_height = ref.height
        ref_transform = ref.transform
        ref_bounds = ref.bounds
        ref_res = ref.res
        ref_count = ref.count
        ref_dtype = ref.dtypes[0]

    # Validate all other files against the reference
    for path in input_paths[1:]:
        with rasterio.open(path) as src:
            # Check CRS
            if src.crs != ref_crs:
                raise ValueError(
                    f"CRS mismatch: '{os.path.basename(path)}' has "
                    f"{src.crs}, expected {ref_crs}"
                )

            # Check dimensions
            if src.width != ref_width or src.height != ref_height:
                raise ValueError(
                    f"Dimension mismatch: '{os.path.basename(path)}' has "
                    f"{src.width}x{src.height}, expected "
                    f"{ref_width}x{ref_height}"
                )

            # Check resolution
            if (
                abs(src.res[0] - ref_res[0]) > tolerance
                or abs(src.res[1] - ref_res[1]) > tolerance
            ):
                raise ValueError(
                    f"Resolution mismatch: '{os.path.basename(path)}' has "
                    f"{src.res}, expected {ref_res}"
                )

            # Check bounds
            src_bounds = src.bounds
            if (
                abs(src_bounds.left - ref_bounds.left) > tolerance
                or abs(src_bounds.bottom - ref_bounds.bottom) > tolerance
                or abs(src_bounds.right - ref_bounds.right) > tolerance
                or abs(src_bounds.top - ref_bounds.top) > tolerance
            ):
                raise ValueError(
                    f"Bounds mismatch: '{os.path.basename(path)}' has "
                    f"bounds {src_bounds}, expected {ref_bounds}"
                )

    return {
        "crs": ref_crs,
        "width": ref_width,
        "height": ref_height,
        "transform": ref_transform,
        "bounds": ref_bounds,
        "resolution": ref_res,
        "count": ref_count,
        "dtype": ref_dtype,
        "num_files": len(input_paths),
    }


def create_temporal_composite(
    input_paths: List[str],
    output_path: str,
    method: str = "median",
    cloud_masks: Optional[List[str]] = None,
    cloud_clear_value: int = 0,
    bands: Optional[List[int]] = None,
    nodata: Optional[float] = None,
    verbose: bool = True,
) -> str:
    """Create a pixel-wise temporal composite from multiple aligned rasters.

    Stacks multiple co-registered rasters along a temporal axis and reduces
    each pixel to a single value using the specified compositing method.
    Optionally excludes cloudy pixels using pre-computed cloud masks.

    Args:
        input_paths (list of str): Paths to input GeoTIFF files. All files
            must share the same CRS, resolution, and spatial extent.
        output_path (str): Path to save the output composite GeoTIFF.
        method (str): Compositing method. One of:
            - 'median': Pixel-wise median (robust to outliers).
            - 'mean': Pixel-wise mean.
            - 'min': Pixel-wise minimum (useful for shadow-free composites).
            - 'max': Pixel-wise maximum (useful for peak NDVI).
            - 'medoid': Selects the observation closest to the median across
              all bands (preserves spectral consistency).
            Defaults to 'median'.
        cloud_masks (list of str, optional): Paths to cloud mask GeoTIFFs
            corresponding to each input file. Must be same length as
            input_paths. Pixels where mask != cloud_clear_value are excluded.
            Defaults to None (no cloud masking).
        cloud_clear_value (int): Value in cloud masks that indicates clear
            sky. Defaults to 0 (matching OmniCloudMask CLEAR constant).
        bands (list of int, optional): 1-based band indices to composite.
            If None, all bands from the first raster are used.
            Defaults to None.
        nodata (float, optional): Nodata value. Pixels with this value in
            any input are excluded from compositing. If None, each input
            uses its own nodata value, and inputs without one use that of
            the first input file. The output keeps the first input's value;
            if none is known, the float32 output uses NaN as nodata.
            Defaults to None.
        verbose (bool): Print progress messages. Defaults to True.

    Returns:
        str: Path to the output composite GeoTIFF file.

    Raises:
        ImportError: If rasterio is not installed.
        ValueError: If method is not one of the supported methods.
        ValueError: If cloud_masks is provided but its length differs
            from input_paths.
        ValueError: If input rasters are not spatially aligned.
        FileNotFoundError: If any input file does not exist.

    Example:
        >>> from geoai.tools.timeseries import create_temporal_composite
        >>> scenes = ["scene_jan.tif", "scene_mar.tif", "scene_jun.tif"]
        >>> create_temporal_composite(
        ...     scenes,
        ...     "median_composite.tif",
        ...     method="median",
        ... )
        'median_composite.tif'
    """
    check_rasterio_available()

    if method not in COMPOSITE_METHODS:
        raise ValueError(
            f"Unknown compositing method '{method}'. "
            f"Supported methods: {COMPOSITE_METHODS}"
        )

    if cloud_masks is not None and len(cloud_masks) != len(input_paths):
        raise ValueError(
            f"Length of cloud_masks ({len(cloud_masks)}) must match "
            f"length of input_paths ({len(input_paths)})"
        )

    for path in input_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file not found: {path}")

    if cloud_masks is not None:
        for path in cloud_masks:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Cloud mask file not found: {path}")

    # Validate spatial alignment
    ref_info = validate_temporal_stack(input_paths)
    height = ref_info["height"]
    width = ref_info["width"]

    # Determine bands to read
    if bands is None:
        bands = list(range(1, ref_info["count"] + 1))

    num_bands = len(bands)
    num_scenes = len(input_paths)

    # The first input's tag is the fallback and the output nodata
    with rasterio.open(input_paths[0]) as src:
        default_nodata = src.nodata

    if verbose:
        logger.info(
            f"Creating {method} composite from {num_scenes} scenes, "
            f"{num_bands} bands, {width}x{height} pixels"
        )

    # Read all scenes into a 4D array (num_scenes, num_bands, H, W)
    stack = np.empty((num_scenes, num_bands, height, width), dtype=np.float32)
    scene_nodatas = []

    for i, path in enumerate(input_paths):
        if verbose:
            logger.info(f"  Reading {i + 1}/{num_scenes}: {os.path.basename(path)}")
        with rasterio.open(path) as src:
            scene_nodatas.append(_scene_nodata(src, nodata, default_nodata))
            for j, band_idx in enumerate(bands):
                stack[i, j] = src.read(band_idx).astype(np.float32)

    # Build valid-pixel mask (num_scenes, H, W)
    valid = np.ones((num_scenes, height, width), dtype=bool)

    # Mark nodata pixels as invalid (including NaN nodata)
    for i, scene_nodata in enumerate(scene_nodatas):
        for j in range(num_bands):
            valid[i] &= ~_nodata_mask(stack[i, j], scene_nodata)

    # Apply cloud masks
    if cloud_masks is not None:
        for i, mask_path in enumerate(cloud_masks):
            with rasterio.open(mask_path) as src:
                cloud_mask = src.read(1)
            valid[i] &= cloud_mask == cloud_clear_value

    # Set invalid pixels to NaN
    for i in range(num_scenes):
        for j in range(num_bands):
            stack[i, j][~valid[i]] = np.nan

    if verbose:
        total_pixels = num_scenes * height * width
        valid_pixels = valid.sum()
        logger.info(
            f"  Valid observations: {valid_pixels}/{total_pixels} "
            f"({valid_pixels / total_pixels * 100:.1f}%)"
        )

    # Compute composite
    if method == "median":
        composite = np.nanmedian(stack, axis=0)
    elif method == "mean":
        composite = np.nanmean(stack, axis=0)
    elif method == "min":
        composite = np.nanmin(stack, axis=0)
    elif method == "max":
        composite = np.nanmax(stack, axis=0)
    elif method == "medoid":
        composite = _compute_medoid(stack)

    # Replace remaining NaN with nodata value
    output_nodata = nodata if nodata is not None else default_nodata
    if output_nodata is None:
        output_nodata = np.nan
    nan_mask = np.isnan(composite)
    composite[nan_mask] = output_nodata

    # Write output
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with rasterio.open(input_paths[0]) as ref:
        profile = ref.profile.copy()

    _use_geotiff_driver(profile)
    profile.update(
        dtype="float32",
        count=num_bands,
        compress="lzw",
        nodata=output_nodata,
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        for j in range(num_bands):
            dst.write(composite[j], j + 1)

    if verbose:
        logger.info(f"  Composite saved to: {output_path}")

    return output_path


def _compute_medoid(stack: np.ndarray) -> np.ndarray:
    """Compute the medoid composite from a temporal stack.

    For each pixel location, selects the temporal observation whose spectral
    vector is closest (Euclidean distance) to the per-pixel median vector.
    This preserves spectral consistency unlike per-band median.

    Args:
        stack (np.ndarray): 4D array of shape (num_scenes, num_bands, H, W).

    Returns:
        np.ndarray: Composite of shape (num_bands, H, W).
    """
    num_scenes, num_bands, height, width = stack.shape

    # Compute the per-pixel median across time
    median_vals = np.nanmedian(stack, axis=0)  # (num_bands, H, W)

    # Compute Euclidean distance from each observation to the median
    # diff shape: (num_scenes, num_bands, H, W)
    diff = stack - median_vals[np.newaxis, :, :, :]
    # distances shape: (num_scenes, H, W)
    distances = np.sqrt(np.nansum(diff**2, axis=1))

    # For pixels where an observation is all-NaN, set distance to inf
    all_nan = np.all(np.isnan(stack), axis=1)  # (num_scenes, H, W)
    distances[all_nan] = np.inf

    # Find the index of the closest observation per pixel
    best_idx = np.argmin(distances, axis=0)  # (H, W)

    # Gather the medoid values using advanced indexing
    composite = np.empty((num_bands, height, width), dtype=np.float32)
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    for j in range(num_bands):
        composite[j] = stack[best_idx, j, rows, cols]

    return composite


def create_cloud_free_composite(
    input_paths: List[str],
    output_path: str,
    red_band: int = 1,
    green_band: int = 2,
    nir_band: int = 3,
    method: str = "median",
    bands: Optional[List[int]] = None,
    nodata: Optional[float] = None,
    include_thin_clouds: bool = False,
    include_shadows: bool = False,
    cloud_mask_dir: Optional[str] = None,
    batch_size: int = 1,
    inference_device: str = "cpu",
    inference_dtype: str = "fp32",
    patch_size: int = 1000,
    model_version: int = 3,
    verbose: bool = True,
) -> str:
    """Create a cloud-free temporal composite using OmniCloudMask.

    This is a convenience function that:
    1. Generates cloud masks for each input scene using OmniCloudMask.
    2. Creates binary clear-sky masks from the cloud predictions.
    3. Creates a temporal composite excluding cloudy pixels.

    Requires the omnicloudmask package to be installed.

    Args:
        input_paths (list of str): Paths to input GeoTIFF files.
        output_path (str): Path to save the cloud-free composite GeoTIFF.
        red_band (int): Band index for Red (1-indexed). Defaults to 1.
        green_band (int): Band index for Green (1-indexed). Defaults to 2.
        nir_band (int): Band index for NIR (1-indexed). Defaults to 3.
        method (str): Compositing method ('median', 'mean', 'min', 'max',
            'medoid'). Defaults to 'median'.
        bands (list of int, optional): Bands to include in the composite.
            If None, all bands are used. Defaults to None.
        nodata (float, optional): Nodata value. Defaults to None.
        include_thin_clouds (bool): If True, thin clouds are treated as
            clear for masking purposes. Defaults to False.
        include_shadows (bool): If True, cloud shadows are treated as
            clear for masking purposes. Defaults to False.
        cloud_mask_dir (str, optional): Directory to save intermediate
            cloud masks. If None, masks are saved to a temporary directory
            and cleaned up after compositing. Defaults to None.
        batch_size (int): OmniCloudMask batch size. Defaults to 1.
        inference_device (str): Device for inference. Defaults to 'cpu'.
        inference_dtype (str): Inference dtype. Defaults to 'fp32'.
        patch_size (int): OmniCloudMask patch size. Defaults to 1000.
        model_version (int): OmniCloudMask model version. Defaults to 3.
        verbose (bool): Print progress messages. Defaults to True.

    Returns:
        str: Path to the output cloud-free composite GeoTIFF.

    Raises:
        ImportError: If omnicloudmask is not installed.
        ImportError: If rasterio is not installed.
        ValueError: If input rasters are not spatially aligned.

    Example:
        >>> from geoai.tools.timeseries import create_cloud_free_composite
        >>> scenes = ["S2_20230101.tif", "S2_20230315.tif", "S2_20230601.tif"]
        >>> create_cloud_free_composite(
        ...     scenes,
        ...     "cloud_free_composite.tif",
        ...     red_band=4,
        ...     green_band=3,
        ...     nir_band=8,
        ...     method="median",
        ... )
        'cloud_free_composite.tif'
    """
    from .cloudmask import (
        check_omnicloudmask_available,
        create_cloud_free_mask,
        predict_cloud_mask,
    )

    check_omnicloudmask_available()
    check_rasterio_available()

    # Determine where to store cloud masks
    use_temp_dir = cloud_mask_dir is None
    if use_temp_dir:
        temp_dir = tempfile.mkdtemp(prefix="geoai_cloudmask_")
        mask_dir = temp_dir
    else:
        mask_dir = cloud_mask_dir
        os.makedirs(mask_dir, exist_ok=True)

    cloud_mask_paths = []

    try:
        if verbose:
            logger.info(f"Generating cloud masks for {len(input_paths)} scenes...")

        for i, path in enumerate(input_paths):
            if verbose:
                logger.info(
                    f"  Cloud masking {i + 1}/{len(input_paths)}: "
                    f"{os.path.basename(path)}"
                )

            # Read the RGB+NIR bands for cloud detection
            with rasterio.open(path) as src:
                red = src.read(red_band).astype(np.float32)
                green = src.read(green_band).astype(np.float32)
                nir = src.read(nir_band).astype(np.float32)
                profile = src.profile.copy()

            # Stack into (3, H, W) for OmniCloudMask
            image = np.stack([red, green, nir], axis=0)

            # Predict cloud mask
            cloud_pred = predict_cloud_mask(
                image,
                batch_size=batch_size,
                inference_device=inference_device,
                inference_dtype=inference_dtype,
                patch_size=patch_size,
                model_version=model_version,
            )

            # Convert to binary clear-sky mask (1 = usable, 0 = not usable)
            clear_mask = create_cloud_free_mask(
                cloud_pred,
                include_thin_clouds=include_thin_clouds,
                include_shadows=include_shadows,
            )

            # Save the binary mask as a GeoTIFF (prefix index to avoid collisions)
            basename = os.path.basename(path)
            name, ext = os.path.splitext(basename)
            if profile["driver"] != "GTiff":
                ext = ".tif"
            mask_path = os.path.join(mask_dir, f"{i:04d}_{name}_clearmask{ext}")

            mask_profile = profile.copy()
            _use_geotiff_driver(mask_profile)
            mask_profile.update(
                dtype="uint8",
                count=1,
                compress="lzw",
                nodata=None,
            )

            with rasterio.open(mask_path, "w", **mask_profile) as dst:
                dst.write(clear_mask, 1)

            cloud_mask_paths.append(mask_path)

        if verbose:
            logger.info("Creating cloud-free composite...")

        # Create composite using clear-sky masks
        # The clear mask has 1 = usable, so cloud_clear_value=1
        result = create_temporal_composite(
            input_paths=input_paths,
            output_path=output_path,
            method=method,
            cloud_masks=cloud_mask_paths,
            cloud_clear_value=1,
            bands=bands,
            nodata=nodata,
            verbose=verbose,
        )

        return result

    finally:
        # Clean up temporary cloud mask files
        if use_temp_dir:
            import shutil

            shutil.rmtree(temp_dir, ignore_errors=True)


def calculate_spectral_index_timeseries(
    input_paths: List[str],
    output_path: str,
    index_type: str = "NDVI",
    red_band: int = 1,
    green_band: int = 2,
    blue_band: int = 3,
    nir_band: int = 4,
    swir1_band: Optional[int] = None,
    nodata: Optional[float] = None,
    scale_factor: float = 1.0,
    verbose: bool = True,
    offset: Union[float, Sequence[float]] = 0.0,
) -> str:
    """Calculate a spectral index across a temporal stack of rasters.

    Computes the specified spectral index for each input scene and writes
    the results as a multi-band GeoTIFF where each band corresponds to one
    timestep in the time series.

    Args:
        input_paths (list of str): Paths to input GeoTIFF files, each
            containing multi-spectral bands. All must be spatially aligned.
        output_path (str): Path to save the output multi-band GeoTIFF.
            Each band in the output represents one timestep.
        index_type (str): Spectral index to compute. One of:
            'NDVI', 'NDWI', 'NDBI', 'EVI', 'SAVI', 'MNDWI'.
            Defaults to 'NDVI'.
        red_band (int): Band index for Red (1-indexed). Defaults to 1.
        green_band (int): Band index for Green (1-indexed). Defaults to 2.
        blue_band (int): Band index for Blue (1-indexed). Defaults to 3.
        nir_band (int): Band index for NIR (1-indexed). Defaults to 4.
        swir1_band (int, optional): Band index for SWIR1 (1-indexed).
            Required for NDBI and MNDWI. Defaults to None.
        nodata (float, optional): Nodata value in the input. Pixels with
            this value are set to NaN in the output. If None, each input
            uses its own nodata value, and inputs without one use that of
            the first input file. Defaults to None.
        scale_factor (float): Factor to divide raw pixel values by to
            convert to reflectance (e.g., 10000.0 for Sentinel-2 L2A).
            Defaults to 1.0 (no scaling).
        verbose (bool): Print progress. Defaults to True.
        offset (float or sequence of float): Value added to raw pixel values
            before dividing by ``scale_factor``, either one for all scenes or
            one per scene. Sentinel-2 L2A products with processing baseline
            04.00 or later (processed since 25 January 2022) need -1000, unless
            the data provider has already applied it. Negative values that
            result from the offset are set to 0. Defaults to 0.0 (no offset).

    Returns:
        str: Path to the output spectral index time-series GeoTIFF.

    Raises:
        ImportError: If rasterio is not installed.
        ValueError: If index_type is not supported.
        ValueError: If required bands for the index are not provided.
        ValueError: If ``offset`` is a sequence whose length differs from
            ``input_paths``.
        ValueError: If input rasters are not spatially aligned.

    Example:
        >>> from geoai.tools.timeseries import calculate_spectral_index_timeseries
        >>> scenes = ["S2_20230101.tif", "S2_20230315.tif", "S2_20230601.tif"]
        >>> calculate_spectral_index_timeseries(
        ...     scenes,
        ...     "ndvi_timeseries.tif",
        ...     index_type="NDVI",
        ...     red_band=4,
        ...     nir_band=8,
        ...     scale_factor=10000.0,
        ...     offset=-1000.0,
        ... )
        'ndvi_timeseries.tif'
    """
    check_rasterio_available()

    index_upper = index_type.upper()
    if index_upper not in SPECTRAL_INDICES:
        raise ValueError(
            f"Unknown spectral index '{index_type}'. "
            f"Supported indices: {list(SPECTRAL_INDICES.keys())}"
        )

    required_bands = SPECTRAL_INDICES[index_upper]["bands"]
    if "swir1" in required_bands and swir1_band is None:
        raise ValueError(
            f"swir1_band is required for {index_upper} but was not provided."
        )

    if np.ndim(offset) == 0:
        offsets = [float(offset)] * len(input_paths)
    else:
        offsets = [float(value) for value in offset]
        if len(offsets) != len(input_paths):
            raise ValueError(
                f"offset has {len(offsets)} values but there are "
                f"{len(input_paths)} input rasters."
            )

    # Validate spatial alignment
    ref_info = validate_temporal_stack(input_paths)
    height = ref_info["height"]
    width = ref_info["width"]
    num_scenes = len(input_paths)

    # The first input's tag is the fallback for untagged inputs
    with rasterio.open(input_paths[0]) as src:
        default_nodata = src.nodata

    if verbose:
        logger.info(
            f"Computing {index_upper} time-series for {num_scenes} scenes, "
            f"{width}x{height} pixels"
        )

    # Map band names to band indices
    band_map = {
        "red": red_band,
        "green": green_band,
        "blue": blue_band,
        "nir": nir_band,
        "swir1": swir1_band,
    }

    eps = 1e-10

    # Compute index for each scene
    index_stack = np.empty((num_scenes, height, width), dtype=np.float32)

    for i, path in enumerate(input_paths):
        if verbose:
            logger.info(f"  Processing {i + 1}/{num_scenes}: {os.path.basename(path)}")

        with rasterio.open(path) as src:
            # Read required bands once and mask nodata before scaling
            scene_nodata = _scene_nodata(src, nodata, default_nodata)
            band_data = {}
            for band_name in required_bands:
                bidx = band_map[band_name]
                raw_data = src.read(bidx)
                is_nodata = _nodata_mask(raw_data, scene_nodata)
                data = raw_data.astype(np.float32)
                # Apply offset; dark pixels can fall below zero
                if offsets[i] != 0.0:
                    data = np.maximum(data + offsets[i], 0.0)
                # Apply scale factor
                if scale_factor != 1.0:
                    data = data / scale_factor
                # Mask nodata
                data[is_nodata] = np.nan
                band_data[band_name] = data

        # Compute the spectral index
        if index_upper == "NDVI":
            nir = band_data["nir"]
            red = band_data["red"]
            index_val = (nir - red) / (nir + red + eps)
        elif index_upper == "NDWI":
            green_arr = band_data["green"]
            nir = band_data["nir"]
            index_val = (green_arr - nir) / (green_arr + nir + eps)
        elif index_upper == "NDBI":
            swir1 = band_data["swir1"]
            nir = band_data["nir"]
            index_val = (swir1 - nir) / (swir1 + nir + eps)
        elif index_upper == "EVI":
            nir = band_data["nir"]
            red = band_data["red"]
            blue = band_data["blue"]
            index_val = 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0 + eps)
        elif index_upper == "SAVI":
            nir = band_data["nir"]
            red = band_data["red"]
            index_val = 1.5 * (nir - red) / (nir + red + 0.5 + eps)
        elif index_upper == "MNDWI":
            green_arr = band_data["green"]
            swir1 = band_data["swir1"]
            index_val = (green_arr - swir1) / (green_arr + swir1 + eps)

        index_stack[i] = index_val

    # Write output
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with rasterio.open(input_paths[0]) as ref:
        profile = ref.profile.copy()

    _use_geotiff_driver(profile)
    profile.update(
        dtype="float32",
        count=num_scenes,
        compress="lzw",
        nodata=np.nan,
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        for i in range(num_scenes):
            dst.write(index_stack[i], i + 1)

    if verbose:
        logger.info(f"  {index_upper} time-series saved to: {output_path}")

    return output_path


def detect_change(
    image1_path: str,
    image2_path: str,
    output_path: str,
    method: str = "difference",
    threshold: Optional[float] = None,
    bands: Optional[List[int]] = None,
    nodata: Optional[float] = None,
    absolute: bool = True,
    verbose: bool = True,
) -> str:
    """Detect changes between two aligned raster images.

    Computes a change map between two co-registered rasters using simple
    image algebra methods. The output can be a continuous change magnitude
    map or a binary change/no-change mask (if threshold is provided).

    Args:
        image1_path (str): Path to the first (earlier) GeoTIFF image.
        image2_path (str): Path to the second (later) GeoTIFF image.
        output_path (str): Path to save the change detection GeoTIFF.
        method (str): Change detection method. One of:
            - 'difference': image2 - image1 (or absolute difference).
            - 'ratio': image2 / image1.
            - 'normalized_difference': (image2 - image1) / (image2 + image1).
            Defaults to 'difference'.
        threshold (float, optional): If provided, the continuous change map
            is thresholded to produce a binary mask where 1 = change and
            0 = no change. The threshold is applied to the absolute value
            of the change metric. Defaults to None (continuous output).
        bands (list of int, optional): 1-based band indices to use for
            change detection. If multiple bands are specified, change
            magnitude is computed as the Euclidean norm across bands.
            If None, uses band 1 only. Defaults to None.
        nodata (float, optional): Nodata value. If None, each image uses its
            own nodata value, and an image without one uses that of the
            first image. Defaults to None.
        absolute (bool): If True, output the absolute value of the change
            metric (for 'difference' and 'normalized_difference' methods).
            Defaults to True.
        verbose (bool): Print progress. Defaults to True.

    Returns:
        str: Path to the output change detection GeoTIFF.

    Raises:
        ImportError: If rasterio is not installed.
        ValueError: If method is not supported.
        ValueError: If images are not spatially aligned.
        FileNotFoundError: If either image file does not exist.

    Example:
        >>> from geoai.tools.timeseries import detect_change
        >>> detect_change(
        ...     "scene_2020.tif",
        ...     "scene_2023.tif",
        ...     "change_map.tif",
        ...     method="normalized_difference",
        ...     bands=[4],
        ...     threshold=0.3,
        ... )
        'change_map.tif'
    """
    check_rasterio_available()

    if method not in CHANGE_METHODS:
        raise ValueError(
            f"Unknown change detection method '{method}'. "
            f"Supported methods: {CHANGE_METHODS}"
        )

    if not os.path.exists(image1_path):
        raise FileNotFoundError(f"Image file not found: {image1_path}")
    if not os.path.exists(image2_path):
        raise FileNotFoundError(f"Image file not found: {image2_path}")

    # Validate spatial alignment
    validate_temporal_stack([image1_path, image2_path])

    if bands is None:
        bands = [1]

    if verbose:
        logger.info(
            f"Detecting changes ({method}) between "
            f"{os.path.basename(image1_path)} and "
            f"{os.path.basename(image2_path)}, bands={bands}"
        )

    # The first image's tag is the fallback for an untagged second image
    with rasterio.open(image1_path) as src:
        default_nodata = src.nodata

    eps = 1e-10

    # Read bands from both images
    with rasterio.open(image1_path) as src1, rasterio.open(image2_path) as src2:
        profile = src1.profile.copy()
        height = src1.height
        width = src1.width

        change_per_band = []
        nodata_mask = np.zeros((height, width), dtype=bool)
        nodata1 = _scene_nodata(src1, nodata, default_nodata)
        nodata2 = _scene_nodata(src2, nodata, default_nodata)

        for band_idx in bands:
            data1 = src1.read(band_idx).astype(np.float32)
            data2 = src2.read(band_idx).astype(np.float32)

            # Track nodata pixels (including NaN nodata)
            nodata_mask |= _nodata_mask(data1, nodata1) | _nodata_mask(data2, nodata2)

            # Compute change metric
            if method == "difference":
                change = data2 - data1
                if absolute:
                    change = np.abs(change)
            elif method == "ratio":
                change = data2 / (data1 + eps)
                both_zero = (data1 == 0) & (data2 == 0)
                if np.any(both_zero):
                    change = np.where(both_zero, np.float32(1.0), change)
            elif method == "normalized_difference":
                change = (data2 - data1) / (data2 + data1 + eps)
                if absolute:
                    change = np.abs(change)

            change_per_band.append(change)

    # Combine bands
    if len(change_per_band) == 1:
        magnitude = change_per_band[0]
    else:
        # Euclidean magnitude across bands
        squared_sum = np.zeros((height, width), dtype=np.float32)
        for change in change_per_band:
            squared_sum += change**2
        magnitude = np.sqrt(squared_sum)

    # Apply nodata mask
    magnitude[nodata_mask] = np.nan

    # Apply threshold if provided
    if threshold is not None:
        if method == "ratio":
            if len(change_per_band) == 1:
                deviation = np.abs(magnitude - 1.0)
            else:
                dev_sq = np.zeros((height, width), dtype=np.float32)
                for change in change_per_band:
                    dev_sq += (change - 1.0) ** 2
                deviation = np.sqrt(dev_sq)
            deviation[nodata_mask] = np.nan
            binary = (deviation > threshold).astype(np.uint8)
        else:
            binary = (np.abs(magnitude) > threshold).astype(np.uint8)
        binary[nodata_mask] = 255  # Use 255 as nodata for uint8
        output_dtype = "uint8"
        output_data = binary
        output_nodata = 255
    else:
        output_dtype = "float32"
        output_data = magnitude
        output_nodata = np.nan

    # Write output
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    _use_geotiff_driver(profile)
    profile.update(
        dtype=output_dtype,
        count=1,
        compress="lzw",
        nodata=output_nodata,
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(output_data, 1)

    if verbose:
        if threshold is not None:
            changed_pixels = (output_data == 1).sum()
            total_valid = (~nodata_mask).sum()
            pct = changed_pixels / total_valid * 100 if total_valid > 0 else 0
            logger.info(f"  Changed pixels: {changed_pixels} ({pct:.1f}%)")
        logger.info(f"  Change map saved to: {output_path}")

    return output_path


def calculate_temporal_statistics(
    input_paths: List[str],
    output_path: str,
    statistics: Optional[List[str]] = None,
    bands: Optional[List[int]] = None,
    nodata: Optional[float] = None,
    verbose: bool = True,
) -> str:
    """Calculate per-pixel temporal statistics across a stack of rasters.

    For each pixel, computes specified statistics across all temporal
    observations. The output is a multi-band GeoTIFF where each band
    corresponds to one statistic. If multiple input bands are requested,
    statistics are computed independently for each band, and bands are
    interleaved in the output as: [band1_stat1, band1_stat2, ...,
    band2_stat1, band2_stat2, ...].

    Args:
        input_paths (list of str): Paths to input GeoTIFF files. All must
            be spatially aligned.
        output_path (str): Path to save the output statistics GeoTIFF.
        statistics (list of str, optional): Statistics to compute. Any
            combination of: 'mean', 'std', 'min', 'max', 'range', 'count',
            'median'. If None, computes all. Defaults to None.
        bands (list of int, optional): 1-based band indices to analyze.
            If None, uses band 1 only. Defaults to None.
        nodata (float, optional): Nodata value. If None, each input uses its
            own nodata value, and inputs without one use that of the first
            input file. Defaults to None.
        verbose (bool): Print progress. Defaults to True.

    Returns:
        str: Path to the output temporal statistics GeoTIFF.

    Raises:
        ImportError: If rasterio is not installed.
        ValueError: If any statistic name is not recognized.
        ValueError: If input rasters are not spatially aligned.

    Example:
        >>> from geoai.tools.timeseries import calculate_temporal_statistics
        >>> ndvi_files = ["ndvi_jan.tif", "ndvi_mar.tif", "ndvi_jun.tif",
        ...               "ndvi_sep.tif", "ndvi_dec.tif"]
        >>> calculate_temporal_statistics(
        ...     ndvi_files,
        ...     "ndvi_stats.tif",
        ...     statistics=["mean", "std", "min", "max", "count"],
        ... )
        'ndvi_stats.tif'
    """
    check_rasterio_available()

    if statistics is None:
        statistics = list(TEMPORAL_STATISTICS)
    else:
        for stat in statistics:
            if stat not in TEMPORAL_STATISTICS:
                raise ValueError(
                    f"Unknown statistic '{stat}'. " f"Supported: {TEMPORAL_STATISTICS}"
                )

    # Validate spatial alignment
    ref_info = validate_temporal_stack(input_paths)
    height = ref_info["height"]
    width = ref_info["width"]
    num_scenes = len(input_paths)

    if bands is None:
        bands = [1]

    # The first input's tag is the fallback for untagged inputs
    with rasterio.open(input_paths[0]) as src:
        default_nodata = src.nodata

    num_output_bands = len(bands) * len(statistics)

    if verbose:
        logger.info(
            f"Computing temporal statistics for {num_scenes} scenes, "
            f"{len(bands)} band(s), {len(statistics)} statistic(s)"
        )

    # Compute statistics for each band
    results = []

    for band_idx in bands:
        if verbose:
            logger.info(f"  Reading band {band_idx}...")

        # Read all scenes for this band
        stack = np.empty((num_scenes, height, width), dtype=np.float32)
        for i, path in enumerate(input_paths):
            with rasterio.open(path) as src:
                stack[i] = src.read(band_idx).astype(np.float32)
                # Mask nodata as NaN (including NaN nodata)
                scene_nodata = _scene_nodata(src, nodata, default_nodata)
                stack[i][_nodata_mask(stack[i], scene_nodata)] = np.nan

        # Compute each requested statistic
        for stat in statistics:
            if verbose:
                logger.info(f"  Computing {stat} for band {band_idx}...")

            if stat == "mean":
                result = np.nanmean(stack, axis=0)
            elif stat == "std":
                result = np.nanstd(stack, axis=0)
            elif stat == "min":
                result = np.nanmin(stack, axis=0)
            elif stat == "max":
                result = np.nanmax(stack, axis=0)
            elif stat == "range":
                result = np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)
            elif stat == "count":
                result = np.sum(~np.isnan(stack), axis=0).astype(np.float32)
            elif stat == "median":
                result = np.nanmedian(stack, axis=0)

            results.append(result)

    # Write output
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with rasterio.open(input_paths[0]) as ref:
        profile = ref.profile.copy()

    _use_geotiff_driver(profile)
    profile.update(
        dtype="float32",
        count=num_output_bands,
        compress="lzw",
        nodata=np.nan,
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        for i, result in enumerate(results):
            dst.write(result, i + 1)

    if verbose:
        logger.info(f"  Temporal statistics saved to: {output_path}")

    return output_path


def _normalize_tz_suffix(tz: Optional[str], basename: str) -> str:
    """Normalize and validate an ISO timezone suffix (Z, +/-HHMM, +/-HH-MM)."""
    if not tz:
        return ""
    if tz.upper() == "Z":
        return "+00:00"
    sign = tz[0]
    rest = tz[1:].replace("-", ":")
    if ":" in rest:
        hh_s, mm_s = rest.split(":", 1)
    elif len(rest) == 4:
        hh_s, mm_s = rest[:2], rest[2:]
    elif len(rest) == 2:
        hh_s, mm_s = rest, "00"
    else:
        raise ValueError(f"Invalid UTC offset {tz!r} in filename '{basename}'.")
    hh = int(hh_s)
    mm = int(mm_s)
    if hh < 0 or hh > 23 or mm < 0 or mm > 59:
        raise ValueError(
            f"Invalid UTC offset {tz!r} in filename '{basename}' "
            "(expected hours 00..23 and minutes 00..59)."
        )
    return f"{sign}{hh:02d}:{mm:02d}"


def _extract_datetime_or_date_from_filename(path: str) -> Optional[datetime]:
    """Extract datetime (preserving up to microsecond precision and UTC offsets) or date."""
    basename = os.path.basename(path)
    m_s2 = re.search(
        r"(\d{8}T\d{6}(?:\.\d+)?)(Z(?![A-Za-z0-9])|[+-]\d{2}[:-]?\d{2}(?![0-9]))?",
        basename,
    )
    if m_s2:
        token = m_s2.group(1)
        tz_raw = m_s2.group(2)
        tz_norm = _normalize_tz_suffix(tz_raw, basename)
        if "." in token:
            whole, frac = token.split(".", 1)
            frac_part = f".{frac[:6]}"
        else:
            whole = token
            frac_part = ""
        iso_str = (
            f"{whole[:4]}-{whole[4:6]}-{whole[6:8]}T"
            f"{whole[9:11]}:{whole[11:13]}:{whole[13:15]}{frac_part}{tz_norm}"
        )
        try:
            return datetime.fromisoformat(iso_str)
        except ValueError:
            if tz_raw:
                raise
    m_iso = re.search(
        r"(\d{4}-\d{2}-\d{2}[T_ ]\d{2}[:-]\d{2}[:-]\d{2}(?:\.\d+)?)"
        r"(Z(?![A-Za-z0-9])|[+-]\d{2}[:-]?\d{2}(?![0-9]))?",
        basename,
    )
    if m_iso:
        token = m_iso.group(1).replace("_", "T").replace(" ", "T")
        tz_raw = m_iso.group(2)
        tz_norm = _normalize_tz_suffix(tz_raw, basename)
        date_part, time_part = token.split("T", 1)
        time_part = time_part.replace("-", ":")
        if "." in time_part:
            t_whole, t_frac = time_part.split(".", 1)
            time_part = f"{t_whole}.{t_frac[:6]}"
        try:
            return datetime.fromisoformat(f"{date_part}T{time_part}{tz_norm}")
        except ValueError:
            if tz_raw:
                raise
    return extract_dates_from_filenames([path])[0]


_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_NAIVE_EPOCH = datetime(1970, 1, 1)


def _datetimes_to_microseconds(dt_list: List[datetime]) -> np.ndarray:
    """Validate naive/aware consistency and convert datetimes to exact integer microseconds."""
    has_tz = [
        d.tzinfo is not None and d.tzinfo.utcoffset(d) is not None for d in dt_list
    ]
    if any(has_tz) and not all(has_tz):
        raise ValueError("Cannot mix timezone-naive and timezone-aware timestamps.")
    if all(has_tz):
        epoch = _UTC_EPOCH
        dt_norm = [d.astimezone(timezone.utc) for d in dt_list]
    else:
        epoch = _NAIVE_EPOCH
        dt_norm = dt_list
    us_vals = []
    for d in dt_norm:
        delta = d - epoch
        us_vals.append(
            (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
        )
    return np.array(us_vals, dtype=np.int64)


def _parse_temporal_positions(
    input_paths: List[str],
    dates: Optional[Sequence[Union[datetime, str, float, int]]],
) -> np.ndarray:
    """Convert dates to integer microseconds (datetimes) or float64 day offsets."""
    n = len(input_paths)
    if dates is None:
        parsed = [_extract_datetime_or_date_from_filename(p) for p in input_paths]
        if all(d is not None for d in parsed):
            return _datetimes_to_microseconds(parsed)  # type: ignore[arg-type]
        logger.info(
            "Could not parse dates for all scenes; using uniform unit steps 0..N-1."
        )
        return np.arange(n, dtype=np.float64)

    if len(dates) != n:
        raise ValueError(
            f"Length of dates ({len(dates)}) must match input_paths ({n})."
        )
    if all(
        not isinstance(d, bool) and isinstance(d, (int, float, np.number))
        for d in dates
    ):
        arr = np.asarray([float(d) for d in dates], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Numeric dates must all be finite.")
        return arr

    dt_list: List[datetime] = []
    for d in dates:
        if isinstance(d, datetime):
            dt_list.append(d)
        elif isinstance(d, str):
            dt_list.append(datetime.fromisoformat(d.strip()))
        else:
            raise ValueError(
                f"Unsupported date value {d!r}; provide datetime, ISO string, or float."
            )
    return _datetimes_to_microseconds(dt_list)


def _interpolate_stack_along_time(
    stack: np.ndarray,
    t_vals: np.ndarray,
    method: str,
    extrapolate: bool,
    max_gap_days: Optional[float],
) -> np.ndarray:
    """Vectorized temporal interpolation along axis 0 for a (T, H, W) array."""
    t_len, height, width = stack.shape
    valid = np.isfinite(stack)
    out = np.where(valid, stack, np.nan)
    if np.all(valid):
        return out

    prev_idx = np.full((t_len, height, width), -1, dtype=np.int32)
    cur_prev = np.full((height, width), -1, dtype=np.int32)
    for ti in range(t_len):
        cur_prev = np.where(valid[ti], ti, cur_prev)
        prev_idx[ti] = cur_prev

    next_idx = np.full((t_len, height, width), -1, dtype=np.int32)
    cur_next = np.full((height, width), -1, dtype=np.int32)
    for ti in range(t_len - 1, -1, -1):
        cur_next = np.where(valid[ti], ti, cur_next)
        next_idx[ti] = cur_next

    is_micros = np.issubdtype(t_vals.dtype, np.integer)
    limit_days = float(max_gap_days) if max_gap_days is not None else None
    t_half = None if is_micros else (t_vals * 0.5)
    half_limit = (limit_days * 0.5) if limit_days is not None else None

    def _pos_gap_ok(hi: Any, lo: Any) -> np.ndarray:
        """Check ``t_vals[hi] - t_vals[lo] <= limit_days`` without float overflow."""
        shape = np.shape(hi) if np.ndim(hi) > 0 else np.shape(lo)
        if limit_days is None:
            return np.ones(shape, dtype=bool)
        if is_micros:
            dt_us = t_vals[hi] - t_vals[lo]
            return (dt_us.astype(np.float64) / 86_400_000_000.0) <= limit_days
        with np.errstate(over="ignore"):
            diff = t_vals[hi] - t_vals[lo]
        overflow = ~np.isfinite(diff)
        if not np.any(overflow):
            return diff <= limit_days
        ok = np.empty(shape, dtype=bool)
        ok[~overflow] = diff[~overflow] <= limit_days
        half_diff = np.asarray(t_half[hi] - t_half[lo])[overflow]
        ok[overflow] = np.isfinite(half_diff) & (half_diff <= half_limit)
        return ok

    def _linear_weight(ti_idx: int, pm: np.ndarray, nm: np.ndarray) -> np.ndarray:
        """Compute normalized linear weights ``(t[ti] - t[pm]) / (t[nm] - t[pm])``."""
        if is_micros:
            dt_us = (t_vals[nm] - t_vals[pm]).astype(np.float64)
            return (t_vals[ti_idx] - t_vals[pm]).astype(np.float64) / dt_us
        with np.errstate(over="ignore"):
            dt_raw = t_vals[nm] - t_vals[pm]
        ov = ~np.isfinite(dt_raw)
        w = np.empty(dt_raw.shape, dtype=np.float64)
        if np.any(~ov):
            w[~ov] = (t_vals[ti_idx] - t_vals[pm[~ov]]) / dt_raw[~ov]
        if np.any(ov):
            w[ov] = (t_half[ti_idx] - t_half[pm[ov]]) / (
                t_half[nm[ov]] - t_half[pm[ov]]
            )
        return w

    def _nearest_is_next(ti_idx: int, pm: np.ndarray, nm: np.ndarray) -> np.ndarray:
        """Return True where ``nm`` is strictly closer to ``ti_idx`` than ``pm``."""
        if is_micros:
            return (t_vals[nm] - t_vals[ti_idx]) < (t_vals[ti_idx] - t_vals[pm])
        with np.errstate(over="ignore"):
            dp = t_vals[ti_idx] - t_vals[pm]
            dn = t_vals[nm] - t_vals[ti_idx]
        ov = (~np.isfinite(dp)) | (~np.isfinite(dn))
        if not np.any(ov):
            return dn < dp
        dp_cmp = np.where(ov, t_half[ti_idx] - t_half[pm], dp)
        dn_cmp = np.where(ov, t_half[nm] - t_half[ti_idx], dn)
        return dn_cmp < dp_cmp

    def _apply_extrapolate(
        ti_idx: int, mask_2d: np.ndarray, idx_2d: np.ndarray, from_prev: bool
    ) -> None:
        if not np.any(mask_2d):
            return
        ey, ex = np.nonzero(mask_2d)
        src_idx = idx_2d[ey, ex]
        ok = _pos_gap_ok(ti_idx, src_idx) if from_prev else _pos_gap_ok(src_idx, ti_idx)
        if np.any(ok):
            out[ti_idx, ey[ok], ex[ok]] = stack[src_idx[ok], ey[ok], ex[ok]]

    for ti in range(t_len):
        missing = ~valid[ti]
        if not np.any(missing):
            continue
        pi = prev_idx[ti]
        ni = next_idx[ti]
        has_prev = pi >= 0
        has_next = ni >= 0
        both = missing & has_prev & has_next

        if np.any(both):
            by, bx = np.nonzero(both)
            p_b = pi[by, bx]
            n_b = ni[by, bx]
            if method == "linear":
                gap_ok = _pos_gap_ok(n_b, p_b)
                if np.any(gap_ok):
                    fy, fx = by[gap_ok], bx[gap_ok]
                    pm, nm = p_b[gap_ok], n_b[gap_ok]
                    w = _linear_weight(ti, pm, nm)
                    vp64 = stack[pm, fy, fx].astype(np.float64)
                    vn64 = stack[nm, fy, fx].astype(np.float64)
                    out[ti, fy, fx] = (vp64 + w * (vn64 - vp64)).astype(out.dtype)
            else:  # nearest
                choose_next = _nearest_is_next(ti, p_b, n_b)
                chosen_b = np.where(choose_next, n_b, p_b)
                hi_b = np.where(choose_next, chosen_b, ti)
                lo_b = np.where(choose_next, ti, chosen_b)
                gap_ok = _pos_gap_ok(hi_b, lo_b)
                if np.any(gap_ok):
                    out[ti, by[gap_ok], bx[gap_ok]] = stack[
                        chosen_b[gap_ok], by[gap_ok], bx[gap_ok]
                    ]

        if extrapolate:
            _apply_extrapolate(ti, missing & has_prev & (~has_next), pi, from_prev=True)
            _apply_extrapolate(
                ti, missing & has_next & (~has_prev), ni, from_prev=False
            )

    return out


def _cleanup_committed_backups(
    output_dir: str,
    exclude_inputs: Sequence[str] = (),
    exclude_resolved: Optional[set] = None,
) -> None:
    """Best-effort sweep of backup files recorded by a previously committed stack."""
    if not os.path.isdir(output_dir):
        return
    try:
        entries = list(os.scandir(output_dir))
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith(".geoai_bak_"):
            continue
        try:
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                continue
        except OSError:
            continue
        marker = os.path.join(entry.path, ".committed")
        if not os.path.lexists(marker) or os.path.islink(marker):
            continue
        try:
            mfd = os.open(
                marker,
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0),
            )
            if not stat.S_ISREG(os.fstat(mfd).st_mode):
                os.close(mfd)
                continue
            with os.fdopen(mfd, "r", encoding="utf-8") as mf:
                data = json.load(mf)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        files = data.get("files")
        if not isinstance(files, list):
            continue
        try:
            skipped = False
            for name in files:
                if (
                    not isinstance(name, str)
                    or name in ("", ".", "..", ".committed")
                    or name != os.path.basename(name)
                ):
                    continue
                target = os.path.join(entry.path, name)
                is_excluded = False
                if exclude_resolved is not None and os.path.lexists(target):
                    if (
                        os.path.normcase(str(Path(target).resolve()))
                        in exclude_resolved
                    ):
                        is_excluded = True
                if not is_excluded and exclude_inputs and os.path.lexists(target):
                    for inp in exclude_inputs:
                        try:
                            if os.path.lexists(inp) and os.path.samefile(target, inp):
                                is_excluded = True
                                break
                        except OSError:
                            continue
                if is_excluded:
                    skipped = True
                    continue
                if (
                    os.path.lexists(target)
                    and not os.path.islink(target)
                    and os.path.isfile(target)
                ):
                    os.remove(target)
            if not skipped:
                os.remove(marker)
                os.rmdir(entry.path)
        except OSError:
            pass


def _validate_output_destinations(
    out_paths: Sequence[str],
    all_inputs: Sequence[str],
    input_resolved: set,
    output_dir: str,
) -> None:
    """Validate destination paths against containment, links, dirs, and inputs."""
    from ._io import validate_destination_path

    out_dir_abs = os.path.normcase(os.path.abspath(output_dir))
    for out_file in out_paths:
        if os.path.normcase(os.path.dirname(os.path.abspath(out_file))) != out_dir_abs:
            raise ValueError(
                f"Output path '{out_file}' escapes output_dir '{output_dir}'."
            )
        validate_destination_path(out_file)
        if os.path.normcase(str(Path(out_file).resolve())) in input_resolved:
            raise ValueError(
                f"Output path '{out_file}' would overwrite an input file. "
                "Specify a separate output_dir or non-colliding suffix."
            )
        if os.path.lexists(out_file):
            for inp in all_inputs:
                if os.path.lexists(inp) and os.path.samefile(out_file, inp):
                    raise ValueError(
                        f"Output path '{out_file}' would overwrite input '{inp}'. "
                        "Specify a separate output_dir or non-colliding suffix."
                    )


def interpolate_temporal_stack(
    input_paths: List[str],
    output_dir: str,
    dates: Optional[Sequence[Union[datetime, str, float, int]]] = None,
    cloud_mask_paths: Optional[Sequence[str]] = None,
    mask_type: str = "cloud",
    method: str = "linear",
    bands: Optional[List[int]] = None,
    nodata: Optional[float] = None,
    extrapolate: bool = False,
    max_gap_days: Optional[float] = None,
    suffix: str = "_filled",
    verbose: bool = True,
) -> List[str]:
    """Interpolate cloudy or NoData gaps along a multi-temporal GeoTIFF stack.

    Useful for filling persistent monsoon cloud gaps across aligned Sentinel-2
    or Landsat scenes. Pixels marked missing by NoData, non-finite values, or
    optional cloud/clear masks are interpolated along the time axis per band
    using spatial tiling to keep memory bounded on large scenes.

    Args:
        input_paths: Aligned input GeoTIFF paths (minimum 2 scenes).
        output_dir: Directory to save gap-filled GeoTIFF outputs.
        dates: Optional timestamps (``datetime``, ISO date strings, or numeric
            day offsets). If ``None``, attempts to parse timestamps/dates from
            filenames and falls back to uniform indices ``0..N-1``.
        cloud_mask_paths: Optional aligned mask GeoTIFFs matching ``input_paths``.
        mask_type: How to interpret ``cloud_mask_paths``:
            - ``'cloud'`` (default): pixels with value ``> 0`` are cloudy/gaps
              (matches raw OmniCloudMask predictions where ``0 = CLEAR``).
            - ``'clear'``: pixels with value ``== 0`` are cloudy/gaps
              (matches ``create_cloud_free_mask`` where ``1 = clear``).
        method: Temporal interpolation method (``'linear'`` or ``'nearest'``).
        bands: Optional 1-indexed list of bands to process (default: all bands).
        nodata: Optional explicit stack-wide NoData sentinel. When ``None``,
            each scene uses its own raster NoData / mask band.
        extrapolate: If ``True``, fill leading/trailing unbracketed gaps using the
            nearest valid observation. Defaults to ``False`` (leave as ``NaN``).
        max_gap_days: Optional maximum allowed temporal gap in days (or date
            units) across which interpolation is permitted.
        suffix: Filename suffix added before the extension. Defaults to ``'_filled'``.
        verbose: Log progress. Defaults to ``True``.

    Returns:
        List of output GeoTIFF file paths matching the order of ``input_paths``.

    Raises:
        ValueError: On invalid arguments, misaligned rasters, duplicate dates,
            or output paths that would overwrite an input file.

    Note:
        Input rasters and cloud masks must remain unmodified for the duration of
        the call. Concurrent calls coordinate publication using per-destination
        ``0o600`` lock files inside the system temporary directory.
    """
    from rasterio.windows import Window

    from ._io import (
        create_temp_path,
        preserve_existing_mode,
        publish_locks,
        remove_stale_sidecars,
    )

    check_rasterio_available()

    method_norm = str(method).strip().lower()
    if method_norm not in INTERPOLATION_METHODS:
        raise ValueError(
            f"Unsupported interpolation method '{method}'. "
            f"Choose from {INTERPOLATION_METHODS}."
        )
    mask_type_norm = str(mask_type).strip().lower()
    if mask_type_norm not in ("cloud", "clear"):
        raise ValueError(
            f"Unsupported mask_type '{mask_type}'. Choose 'cloud' or 'clear'."
        )
    if max_gap_days is not None and (
        isinstance(max_gap_days, bool)
        or not isinstance(max_gap_days, (int, float, np.number))
        or not np.isfinite(float(max_gap_days))
        or float(max_gap_days) <= 0.0
    ):
        raise ValueError(f"max_gap_days must be finite and > 0, got {max_gap_days!r}.")
    if not isinstance(suffix, str):
        raise ValueError(f"suffix must be a string, got {type(suffix).__name__}.")
    if (
        "/" in suffix
        or "\\" in suffix
        or os.sep in suffix
        or (os.altsep and os.altsep in suffix)
        or "\x00" in suffix
    ):
        raise ValueError(
            f"suffix cannot contain path separators or null bytes, got {suffix!r}."
        )

    meta = validate_temporal_stack(input_paths)
    num_scenes = meta["num_files"]
    num_bands_ref = meta["count"]
    height, width = meta["height"], meta["width"]
    ref_transform_tuple = tuple(meta["transform"])[:6]

    if bands is None:
        bands = list(range(1, num_bands_ref + 1))
    elif not bands:
        raise ValueError("bands cannot be empty when specified.")

    # Verify affine transform and band counts across every scene
    for path in input_paths:
        with rasterio.open(path) as src:
            if not np.allclose(
                tuple(src.transform)[:6], ref_transform_tuple, rtol=0.0, atol=1e-6
            ):
                raise ValueError(
                    f"Transform mismatch for '{os.path.basename(path)}': "
                    f"{tuple(src.transform)[:6]} != {ref_transform_tuple}."
                )
            for b in bands:
                if b < 1 or b > src.count:
                    raise ValueError(
                        f"Band index {b} out of range [1, {src.count}] for "
                        f"'{os.path.basename(path)}'."
                    )

    t_vals = _parse_temporal_positions(input_paths, dates)
    order = np.argsort(t_vals, kind="mergesort")
    t_sorted = t_vals[order]
    if np.any(np.diff(t_sorted) <= 0.0):
        raise ValueError(
            "Scene timestamps/dates must be strictly distinct for temporal interpolation."
        )

    mask_sorted: Optional[List[str]] = None
    if cloud_mask_paths is not None:
        if len(cloud_mask_paths) != num_scenes:
            raise ValueError(
                f"Length of cloud_mask_paths ({len(cloud_mask_paths)}) must match "
                f"input_paths ({num_scenes})."
            )
        validate_temporal_stack([input_paths[0], *cloud_mask_paths])
        for mpath in cloud_mask_paths:
            with rasterio.open(mpath) as msrc:
                if (
                    mask_type_norm == "cloud"
                    and msrc.nodata is not None
                    and msrc.nodata == 0
                ):
                    raise ValueError(
                        f"Cloud mask '{os.path.basename(os.fspath(mpath))}' declares "
                        "nodata=0, which conflicts with the CLEAR sentinel (0) in "
                        "mask_type='cloud'. Clear nodata metadata or use a non-zero "
                        "nodata value."
                    )
                if not np.allclose(
                    tuple(msrc.transform)[:6], ref_transform_tuple, rtol=0.0, atol=1e-6
                ):
                    raise ValueError(
                        f"Transform mismatch for mask '{os.path.basename(os.fspath(mpath))}': "
                        f"{tuple(msrc.transform)[:6]} != {ref_transform_tuple}."
                    )
        mask_sorted = [os.fspath(cloud_mask_paths[int(i)]) for i in order]

    paths_sorted = [input_paths[int(i)] for i in order]

    # Build collision-free output paths (case-insensitive) and reject overwrites upfront
    lower_stems = [
        os.path.splitext(os.path.basename(p))[0].lower() for p in input_paths
    ]
    has_dup_stems = len(set(lower_stems)) != len(lower_stems)
    out_paths: List[str] = []
    for orig_idx, in_path in enumerate(input_paths):
        stem, ext = os.path.splitext(os.path.basename(in_path))
        prefix = f"{orig_idx:04d}_" if has_dup_stems else ""
        out_name = f"{prefix}{stem}{suffix}{ext or '.tif'}"
        out_paths.append(os.path.join(output_dir, out_name))
    # Also ensure distinct extensions/paths cannot collide case-insensitively
    norm_outs = [os.path.normcase(os.path.abspath(p)) for p in out_paths]
    if len(set(norm_outs)) != len(norm_outs):
        out_paths = []
        for orig_idx, in_path in enumerate(input_paths):
            stem, ext = os.path.splitext(os.path.basename(in_path))
            out_paths.append(
                os.path.join(
                    output_dir, f"{orig_idx:04d}_{stem}{suffix}{ext or '.tif'}"
                )
            )

    all_inputs: List[str] = list(input_paths)
    if mask_sorted is not None:
        all_inputs.extend(mask_sorted)
    input_resolved = {os.path.normcase(str(Path(p).resolve())) for p in all_inputs}
    _validate_output_destinations(out_paths, all_inputs, input_resolved, output_dir)

    if verbose:
        logger.info(
            "Temporal %s gap-filling across %d scenes and %d band(s)...",
            method_norm,
            num_scenes,
            len(bands),
        )

    os.makedirs(output_dir, exist_ok=True)
    real_output_dir = os.path.realpath(output_dir)
    pinned_out_paths = [
        os.path.join(real_output_dir, os.path.basename(p)) for p in out_paths
    ]
    stage_dir = tempfile.mkdtemp(dir=real_output_dir, prefix=".geoai_stage_")
    tmp_paths: List[str] = []
    try:
        # Probe actual destination filesystem uniqueness before staging/publishing
        # (catches APFS NFC/NFD aliases with zero false positives on Linux ext4).
        probe_dir = tempfile.mkdtemp(dir=stage_dir, prefix="_probe_")
        probe_files: List[str] = []
        fs_collision = False
        try:
            for p in pinned_out_paths:
                probe_path = os.path.join(probe_dir, os.path.basename(p))
                try:
                    fd = os.open(
                        probe_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
                    )
                except FileExistsError:
                    fs_collision = True
                    break
                os.close(fd)
                probe_files.append(probe_path)
        finally:
            for pf in probe_files:
                try:
                    os.remove(pf)
                except OSError:
                    pass
            try:
                os.rmdir(probe_dir)
            except OSError:
                pass
        if fs_collision:
            out_paths = [
                os.path.join(
                    output_dir,
                    f"{orig_idx:04d}_{os.path.splitext(os.path.basename(in_path))[0]}"
                    f"{suffix}{os.path.splitext(os.path.basename(in_path))[1] or '.tif'}",
                )
                for orig_idx, in_path in enumerate(input_paths)
            ]
            _validate_output_destinations(
                out_paths, all_inputs, input_resolved, output_dir
            )
            pinned_out_paths = [
                os.path.join(real_output_dir, os.path.basename(p)) for p in out_paths
            ]

        for orig_idx, in_path in enumerate(input_paths):
            with rasterio.open(in_path) as ref:
                profile = {
                    "driver": "GTiff",
                    "height": ref.height,
                    "width": ref.width,
                    "count": len(bands),
                    "dtype": "float32",
                    "crs": ref.crs,
                    "transform": ref.transform,
                    "compress": "lzw",
                    "nodata": np.nan,
                }
                descs = ref.descriptions or ()
                band_descs = [
                    descs[b - 1] if (b - 1) < len(descs) else None for b in bands
                ]
            tmp_file = create_temp_path(stage_dir, f".tmp_{orig_idx:04d}_", ".tif")
            tmp_paths.append(tmp_file)
            with rasterio.open(tmp_file, "w", **profile) as dst_init:
                for out_b, desc in enumerate(band_descs, start=1):
                    if desc:
                        dst_init.set_band_description(out_b, desc)

        tmp_paths_sorted = [tmp_paths[int(i)] for i in order]
        scene_nodatas: List[Optional[float]] = []
        scene_scales: List[Tuple[float, ...]] = []
        scene_offsets: List[Tuple[float, ...]] = []
        for spath in paths_sorted:
            with rasterio.open(spath) as src:
                scene_nodatas.append(src.nodata if nodata is None else nodata)
                scene_scales.append(tuple(float(s) for s in src.scales))
                scene_offsets.append(tuple(float(o) for o in src.offsets))

        # Keep working arrays (~17 bytes per scene-pixel) within ~64 MB per window
        max_pixels_per_window = max(1, (64 * 1024 * 1024) // max(1, num_scenes * 17))
        budget_win = max(16, int(math.isqrt(max_pixels_per_window)))
        win_size = min(max(1, int(_INTERPOLATE_WINDOW_SIZE)), budget_win)
        use_open_handles = num_scenes <= 64

        with ExitStack() as stack_ctx:
            src_handles = (
                [stack_ctx.enter_context(rasterio.open(p)) for p in paths_sorted]
                if use_open_handles
                else None
            )
            mask_handles = (
                [stack_ctx.enter_context(rasterio.open(m)) for m in mask_sorted]
                if (use_open_handles and mask_sorted is not None)
                else None
            )
            dst_handles = (
                [
                    stack_ctx.enter_context(rasterio.open(tp, "r+"))
                    for tp in tmp_paths_sorted
                ]
                if use_open_handles
                else None
            )

            for r0 in range(0, height, win_size):
                win_h = min(win_size, height - r0)
                for c0 in range(0, width, win_size):
                    win_w = min(win_size, width - c0)
                    win = Window(c0, r0, win_w, win_h)

                    gap_win: Optional[np.ndarray] = None
                    if mask_sorted is not None:
                        gap_win = np.zeros((num_scenes, win_h, win_w), dtype=bool)
                        for si, mpath in enumerate(mask_sorted):
                            if mask_handles is not None:
                                msrc = mask_handles[si]
                                m_arr = msrc.read(1, window=win)
                                m_valid = msrc.read_masks(1, window=win) > 0
                                m_nd = msrc.nodata
                            else:
                                with rasterio.open(mpath) as msrc:
                                    m_arr = msrc.read(1, window=win)
                                    m_valid = msrc.read_masks(1, window=win) > 0
                                    m_nd = msrc.nodata
                            if m_nd is not None:
                                m_valid &= ~_nodata_mask(m_arr, m_nd)
                            if np.issubdtype(m_arr.dtype, np.floating):
                                m_valid &= np.isfinite(m_arr)
                            gap_win[si] = (~m_valid) | (
                                (m_arr > 0)
                                if mask_type_norm == "cloud"
                                else (m_arr == 0)
                            )

                    for band_pos, b_idx in enumerate(bands, start=1):
                        win_stack = np.empty(
                            (num_scenes, win_h, win_w), dtype=np.float32
                        )
                        for si, spath in enumerate(paths_sorted):
                            if src_handles is not None:
                                src = src_handles[si]
                                raw_arr = src.read(b_idx, window=win)
                                bmask = src.read_masks(b_idx, window=win)
                            else:
                                with rasterio.open(spath) as src:
                                    raw_arr = src.read(b_idx, window=win)
                                    bmask = src.read_masks(b_idx, window=win)

                            invalid = bmask == 0
                            nd = scene_nodatas[si]
                            if nd is not None:
                                invalid |= _nodata_mask(raw_arr, nd)
                            if gap_win is not None:
                                invalid |= gap_win[si]

                            scale = scene_scales[si][b_idx - 1]
                            offset = scene_offsets[si][b_idx - 1]
                            raw_finite = (~invalid) & np.isfinite(raw_arr)
                            with np.errstate(over="ignore"):
                                phys64 = (
                                    raw_arr.astype(np.float64) * scale + offset
                                    if (scale != 1.0 or offset != 0.0)
                                    else raw_arr.astype(np.float64)
                                )
                            if np.any(raw_finite):
                                max_f32 = float(np.finfo(np.float32).max)
                                vals = phys64[raw_finite]
                                if np.any(~np.isfinite(vals)) or np.any(
                                    np.abs(vals) > max_f32
                                ):
                                    raise ValueError(
                                        f"Scene '{os.path.basename(spath)}' contains finite "
                                        "values outside float32 range; float32 output would overflow."
                                    )
                            phys64[invalid] = np.nan
                            arr = phys64.astype(np.float32)
                            win_stack[si] = arr

                        filled_win = _interpolate_stack_along_time(
                            win_stack, t_sorted, method_norm, extrapolate, max_gap_days
                        )

                        for si, tmp_file in enumerate(tmp_paths_sorted):
                            if dst_handles is not None:
                                dst_handles[si].write(
                                    filled_win[si], indexes=band_pos, window=win
                                )
                            else:
                                with rasterio.open(tmp_file, "r+") as dst:
                                    dst.write(
                                        filled_win[si], indexes=band_pos, window=win
                                    )

        with publish_locks(pinned_out_paths):
            _validate_output_destinations(
                pinned_out_paths, all_inputs, input_resolved, real_output_dir
            )
            _cleanup_committed_backups(
                real_output_dir,
                exclude_inputs=all_inputs,
                exclude_resolved=input_resolved,
            )

            commit_records: List[Dict[str, Any]] = []
            bak_dir: Optional[str] = None
            tmp_marker: Optional[str] = None
            committed_marker: Optional[str] = None
            commit_succeeded = False
            try:
                for idx_commit, (tmp_file, out_file) in enumerate(
                    zip(tmp_paths, pinned_out_paths)
                ):
                    preserve_existing_mode(tmp_file, out_file)
                    bak_file: Optional[str] = None
                    if os.path.lexists(out_file):
                        if bak_dir is None:
                            bak_dir = tempfile.mkdtemp(
                                dir=real_output_dir, prefix=".geoai_bak_"
                            )
                        bak_file = os.path.join(bak_dir, f"{idx_commit:04d}.tif")
                    rec: Dict[str, Any] = {
                        "out": out_file,
                        "tmp": tmp_file,
                        "bak": bak_file,
                        "moved_orig": False,
                        "installed_new": False,
                    }
                    commit_records.append(rec)
                    if bak_file is not None:
                        os.replace(out_file, bak_file)
                        rec["moved_orig"] = True
                    os.replace(tmp_file, out_file)
                    rec["installed_new"] = True
                if bak_dir is not None:
                    bak_names = [
                        os.path.basename(rec["bak"])
                        for rec in commit_records
                        if rec["bak"] is not None
                    ]
                    tmp_marker = create_temp_path(bak_dir, ".committing_", ".tmp")
                    mfd = os.open(
                        tmp_marker,
                        os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                    )
                    with os.fdopen(mfd, "w", encoding="utf-8") as mf:
                        json.dump({"files": bak_names}, mf)
                        mf.write("\n")
                        mf.flush()
                        os.fsync(mf.fileno())
                    committed_marker = os.path.join(bak_dir, ".committed")
                    os.replace(tmp_marker, committed_marker)
                    tmp_marker = None
                commit_succeeded = True
            except BaseException as exc:
                if committed_marker is not None and os.path.lexists(committed_marker):
                    logger.warning(
                        "Outputs were committed, but post-commit step in '%s' "
                        "(marker '%s') was interrupted: %s",
                        bak_dir,
                        committed_marker,
                        exc,
                    )
                    if hasattr(exc, "add_note"):
                        exc.add_note(
                            f"geoai committed outputs successfully; backup cleanup "
                            f"interrupted (marker preserved at '{committed_marker}' "
                            f"inside '{bak_dir}')."
                        )
                    raise
                if tmp_marker is not None and os.path.lexists(tmp_marker):
                    try:
                        os.remove(tmp_marker)
                    except OSError:
                        pass
                failed_restores: List[str] = []
                failed_cleanups: List[str] = []
                for rec in reversed(commit_records):
                    out_f = rec["out"]
                    bak_f = rec["bak"]
                    if bak_f is not None and os.path.lexists(bak_f):
                        try:
                            os.replace(bak_f, out_f)
                        except OSError as restore_err:
                            logger.error(
                                "Failed to restore backup '%s' to '%s': %s",
                                bak_f,
                                out_f,
                                restore_err,
                            )
                            failed_restores.append(bak_f)
                    elif bak_f is None and (
                        rec["installed_new"]
                        or (not os.path.lexists(rec["tmp"]) and os.path.lexists(out_f))
                    ):
                        try:
                            os.remove(out_f)
                        except OSError as rm_err:
                            logger.error(
                                "Failed to remove partially installed output '%s': %s",
                                out_f,
                                rm_err,
                            )
                            failed_cleanups.append(out_f)
                if bak_dir is not None and not failed_restores:
                    try:
                        os.rmdir(bak_dir)
                    except OSError:
                        pass
                if failed_restores or failed_cleanups:
                    if failed_restores:
                        logger.error(
                            "Unrestored backups preserved on disk: %s", failed_restores
                        )
                    if failed_cleanups:
                        logger.error(
                            "Partially installed outputs left on disk: %s",
                            failed_cleanups,
                        )
                    if isinstance(exc, Exception):
                        parts = []
                        if failed_restores:
                            parts.append(
                                f"unrestored backups preserved at: {failed_restores}"
                            )
                        if failed_cleanups:
                            parts.append(
                                f"partially installed outputs left at: {failed_cleanups}"
                            )
                        raise RuntimeError(
                            f"Commit failed ({exc}); {'; '.join(parts)}"
                        ) from exc
                raise

            if commit_succeeded:
                for out_file in pinned_out_paths:
                    remove_stale_sidecars(out_file)

            if commit_succeeded and bak_dir is not None:
                try:
                    for rec in commit_records:
                        bak_f = rec["bak"]
                        if bak_f is not None and os.path.lexists(bak_f):
                            os.remove(bak_f)
                    if committed_marker is not None and os.path.lexists(
                        committed_marker
                    ):
                        os.remove(committed_marker)
                    if os.path.isdir(bak_dir):
                        os.rmdir(bak_dir)
                except OSError as cleanup_err:
                    logger.warning(
                        "Outputs were committed, but cleanup of backup directory "
                        "'%s' (marker '%s') failed: %s",
                        bak_dir,
                        committed_marker,
                        cleanup_err,
                    )
                except BaseException as cleanup_exc:
                    logger.warning(
                        "Outputs were committed, but cleanup of backup directory "
                        "'%s' (marker '%s') was interrupted: %s",
                        bak_dir,
                        committed_marker,
                        cleanup_exc,
                    )
                    if hasattr(cleanup_exc, "add_note"):
                        cleanup_exc.add_note(
                            f"geoai committed outputs successfully; backup cleanup "
                            f"interrupted (marker preserved at '{committed_marker}' "
                            f"inside '{bak_dir}')."
                        )
                    raise
    finally:
        for tmp_file in tmp_paths:
            if os.path.lexists(tmp_file):
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass
        try:
            os.rmdir(stage_dir)
        except OSError:
            pass

    return out_paths
