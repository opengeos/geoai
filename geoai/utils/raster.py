"""Raster I/O and processing utilities."""

# Standard Library
import logging
import math
import os
import shutil
import subprocess
import tempfile
import warnings
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

# Third-Party Libraries
import geopandas as gpd
import leafmap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rioxarray as rxr
import xarray as xr
from rasterio import features
from rasterio.plot import show
from rasterio.windows import Window
from scipy.ndimage import binary_fill_holes
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box, shape
from .._raster_profile import _mask_extension, _use_driver_for_output
from ..progress import tqdm

logger = logging.getLogger(__name__)

__all__ = [
    "RasterMetadata",
    "read_raster_metadata",
    "calc_stats",
    "get_raster_info",
    "get_raster_stats",
    "print_raster_info",
    "get_raster_info_gdal",
    "clip_raster_by_bbox",
    "raster_to_vector",
    "raster_to_vector_batch",
    "vector_to_raster",
    "batch_vector_to_raster",
    "masks_to_vector",
    "read_raster",
    "read_vector",
    "mosaic_geotiffs",
    "write_colormap",
    "get_raster_resolution",
    "stack_bands",
    "clean_instance_mask",
    "write_cog",
]


# ---------------------------------------------------------------------------
# Rasterio boilerplate helper
# ---------------------------------------------------------------------------

from typing import NamedTuple


class RasterMetadata(NamedTuple):
    """Commonly-needed raster metadata returned by :func:`read_raster_metadata`.

    This avoids repeating the ``with rasterio.open(...) as src:`` boilerplate
    every time you need CRS, transform, bounds, shape, or nodata.
    """

    crs: Any
    transform: Any
    bounds: Any
    width: int
    height: int
    count: int
    dtype: str
    nodata: Optional[float]
    driver: str


def read_raster_metadata(raster_path: str) -> RasterMetadata:
    """Read common metadata from a raster file without loading pixel data.

    This is a thin wrapper around ``rasterio.open()`` that extracts the
    fields most frequently needed (CRS, transform, bounds, shape, dtype,
    nodata) and returns them as a lightweight :class:`RasterMetadata`
    named-tuple.  Use it to eliminate repeated ``with rasterio.open(…)``
    blocks that only inspect metadata.

    Args:
        raster_path: Path to the raster file.

    Returns:
        A :class:`RasterMetadata` named-tuple with the raster's metadata.
    """
    with rasterio.open(raster_path) as src:
        return RasterMetadata(
            crs=src.crs,
            transform=src.transform,
            bounds=src.bounds,
            width=src.width,
            height=src.height,
            count=src.count,
            dtype=src.dtypes[0],
            nodata=src.nodata,
            driver=src.driver,
        )


def calc_stats(dataset, divide_by: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate the statistics (mean and std) for the entire dataset.

    This function is adapted from the plot_batch() function in the torchgeo library at
    https://torchgeo.readthedocs.io/en/stable/tutorials/earth_surface_water.html.
    Credit to the torchgeo developers for the original implementation.

    Warning: This is an approximation. The correct value should take into account the
    mean for the whole dataset for computing individual stds.

    Args:
        dataset (RasterDataset): The dataset to calculate statistics for.
        divide_by (float, optional): The value to divide the image data by. Defaults to 1.0.

    Returns:
        Tuple[np.ndarray, np.ndarray]: The mean and standard deviation for each band.
    """

    # To avoid loading the entire dataset in memory, we will loop through each img
    # The filenames will be retrieved from the dataset's rtree index
    index = dataset.index
    get_size = getattr(index, "get_size", None)
    if callable(get_size):
        size = get_size()
        if isinstance(size, int) and size == 0:
            raise ValueError("Dataset contains no raster files to compute statistics.")

    try:
        bounds = index.bounds
        if (
            bounds is None
            or len(bounds) == 0
            or (
                len(bounds) % 2 == 0
                and any(
                    bounds[i] > bounds[i + len(bounds) // 2]
                    for i in range(len(bounds) // 2)
                )
            )
        ):
            raise ValueError("Dataset contains no raster files to compute statistics.")
        files = [item.object for item in index.intersection(bounds, objects=True)]
    except Exception as e:
        if type(e).__name__ == "RTreeError":
            raise ValueError(
                "Dataset contains no raster files to compute statistics."
            ) from e
        raise

    if not files:
        raise ValueError("Dataset contains no raster files to compute statistics.")

    # Resetting statistics
    accum_mean = 0
    accum_std = 0
    files_with_data = 0

    for file in files:
        with rasterio.open(file) as src:
            img = src.read(masked=True) / divide_by  # type: ignore
        pixels = img.reshape((img.shape[0], -1))
        # A band that is all nodata adds 0 here and is not counted below
        accum_mean += np.ma.filled(pixels.mean(axis=1), 0)
        accum_std += np.ma.filled(pixels.std(axis=1), 0)
        files_with_data += pixels.count(axis=1) > 0

    if np.any(files_with_data == 0):
        raise ValueError("At least one band has no valid (non-nodata) pixels.")

    # at the end, we shall have 2 vectors with length n=chnls
    # we will average them considering the number of images with valid pixels
    return accum_mean / files_with_data, accum_std / files_with_data


def get_raster_info(raster_path: str) -> Dict[str, Any]:
    """Display basic information about a raster dataset.

    Args:
        raster_path (str): Path to the raster file

    Returns:
        dict: Dictionary containing the basic information about the raster
    """
    # Open the raster dataset
    with rasterio.open(raster_path) as src:
        # Get basic metadata

        info = {
            "driver": src.driver,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": src.dtypes[0],
            "crs": src.crs.to_string() if src.crs else "No CRS defined",
            "transform": src.transform,
            "bounds": src.bounds,
            "resolution": (abs(src.transform[0]), abs(src.transform[4])),
            "nodata": src.nodata,
        }

        # Calculate statistics for each band
        stats = []
        for i in range(1, src.count + 1):
            band = src.read(i, masked=True)
            band_stats = {
                "band": i,
                "min": float(band.min()),
                "max": float(band.max()),
                "mean": float(band.mean()),
                "std": float(band.std()),
            }
            stats.append(band_stats)

        info["band_stats"] = stats

    return info


def get_raster_stats(raster_path: str, divide_by: float = 1.0) -> Dict[str, Any]:
    """Calculate statistics for each band in a raster dataset.

    This function computes min, max, mean, and standard deviation values
    for each band in the provided raster, returning results in a dictionary
    with lists for each statistic type.

    Args:
        raster_path (str): Path to the raster file
        divide_by (float, optional): Value to divide pixel values by.
            Defaults to 1.0, which keeps the original pixel

    Returns:
        dict: Dictionary containing lists of statistics with keys:
            - 'min': List of minimum values for each band
            - 'max': List of maximum values for each band
            - 'mean': List of mean values for each band
            - 'std': List of standard deviation values for each band
    """
    # Initialize the results dictionary with empty lists
    stats = {"min": [], "max": [], "mean": [], "std": []}

    # Open the raster dataset
    with rasterio.open(raster_path) as src:
        # Calculate statistics for each band
        for i in range(1, src.count + 1):
            band = src.read(i, masked=True)

            # Append statistics for this band to each list
            stats["min"].append(float(band.min()) / divide_by)
            stats["max"].append(float(band.max()) / divide_by)
            stats["mean"].append(float(band.mean()) / divide_by)
            stats["std"].append(float(band.std()) / divide_by)

    return stats


def print_raster_info(
    raster_path: str, show_preview: bool = True, figsize: Tuple[int, int] = (10, 8)
) -> Optional[Dict[str, Any]]:
    """Print formatted information about a raster dataset and optionally show a preview.

    Args:
        raster_path (str): Path to the raster file
        show_preview (bool, optional): Whether to display a visual preview of the raster.
            Defaults to True.
        figsize (tuple, optional): Figure size as (width, height). Defaults to (10, 8).

    Returns:
        dict: Dictionary containing raster information if successful, None otherwise
    """
    try:
        info = get_raster_info(raster_path)

        # Print basic information
        print(f"===== RASTER INFORMATION: {raster_path} =====")
        print(f"Driver: {info['driver']}")
        print(f"Dimensions: {info['width']} x {info['height']} pixels")
        print(f"Number of bands: {info['count']}")
        print(f"Data type: {info['dtype']}")
        print(f"Coordinate Reference System: {info['crs']}")
        print(f"Georeferenced Bounds: {info['bounds']}")
        print(f"Pixel Resolution: {info['resolution'][0]}, {info['resolution'][1]}")
        print(f"NoData Value: {info['nodata']}")

        # Print band statistics
        print("----- Band Statistics -----")
        for band_stat in info["band_stats"]:
            print(f"Band {band_stat['band']}:")
            print(f"  Min: {band_stat['min']:.2f}")
            print(f"  Max: {band_stat['max']:.2f}")
            print(f"  Mean: {band_stat['mean']:.2f}")
            print(f"  Std Dev: {band_stat['std']:.2f}")

        # Show a preview if requested
        if show_preview:
            with rasterio.open(raster_path) as src:
                # For multi-band images, show RGB composite or first band
                if src.count >= 3:
                    # Try to show RGB composite
                    rgb = np.dstack([src.read(i) for i in range(1, 4)])
                    plt.figure(figsize=figsize)
                    plt.imshow(rgb)
                    plt.title(f"RGB Preview: {raster_path}")
                else:
                    # Show first band for single-band images
                    plt.figure(figsize=figsize)
                    show(
                        src.read(1),
                        cmap="viridis",
                        title=f"Band 1 Preview: {raster_path}",
                    )
                    plt.colorbar(label="Pixel Value")
                plt.show()

    except (OSError, ValueError) as e:
        logger.error("Error reading raster: %s", str(e))


def get_raster_info_gdal(raster_path: str) -> Optional[Dict[str, Any]]:
    """Get basic information about a raster dataset using GDAL.

    Args:
        raster_path (str): Path to the raster file

    Returns:
        dict: Dictionary containing the basic information about the raster,
            or None if the file cannot be opened
    """

    from osgeo import gdal

    # Open the dataset
    ds = gdal.Open(raster_path)
    if ds is None:
        logger.error("Could not open %s", raster_path)
        return None

    # Get basic information
    info = {
        "driver": ds.GetDriver().ShortName,
        "width": ds.RasterXSize,
        "height": ds.RasterYSize,
        "count": ds.RasterCount,
        "projection": ds.GetProjection(),
        "geotransform": ds.GetGeoTransform(),
    }

    # Calculate resolution
    gt = ds.GetGeoTransform()
    if gt:
        info["resolution"] = (abs(gt[1]), abs(gt[5]))
        info["origin"] = (gt[0], gt[3])

    # Get band information
    bands_info = []
    for i in range(1, ds.RasterCount + 1):
        band = ds.GetRasterBand(i)
        stats = band.GetStatistics(True, True)
        band_info = {
            "band": i,
            "datatype": gdal.GetDataTypeName(band.DataType),
            "min": stats[0],
            "max": stats[1],
            "mean": stats[2],
            "std": stats[3],
            "nodata": band.GetNoDataValue(),
        }
        bands_info.append(band_info)

    info["bands"] = bands_info

    # Close the dataset
    ds = None

    return info


def clip_raster_by_bbox(
    input_raster: str,
    output_raster: str,
    bbox: List[float],
    bands: Optional[List[int]] = None,
    bbox_type: str = "geo",
    bbox_crs: Optional[str] = None,
) -> str:
    """
    Clip a raster dataset using a bounding box and optionally select specific bands.

    Args:
        input_raster (str): Path to the input raster file.
        output_raster (str): Path where the clipped raster will be saved.
        bbox (tuple): Bounding box coordinates either as:
                     - Geographic coordinates (minx, miny, maxx, maxy) if bbox_type="geo"
                     - Pixel indices (min_row, min_col, max_row, max_col) if bbox_type="pixel"
        bands (list, optional): List of band indices to keep (1-based indexing).
                               If None, all bands will be kept.
        bbox_type (str, optional): Type of bounding box coordinates. Either "geo" for
                                  geographic coordinates or "pixel" for row/column indices.
                                  Default is "geo".
        bbox_crs (str or dict, optional): CRS of the bbox if different from the raster CRS.
                                         Can be provided as EPSG code (e.g., "EPSG:4326") or
                                         as a proj4 string. Only applies when bbox_type="geo".
                                         If None, assumes bbox is in the same CRS as the raster.

    Returns:
        str: Path to the clipped output raster.

    Raises:
        ImportError: If required dependencies are not installed.
        ValueError: If the bbox is invalid, bands are out of range, or bbox_type is invalid.
        RuntimeError: If the clipping operation fails.

    Examples:
        Clip using geographic coordinates in the same CRS as the raster
        >>> clip_raster_by_bbox('input.tif', 'clipped_geo.tif', (100, 200, 300, 400))
        'clipped_geo.tif'

        Clip using WGS84 coordinates when the raster is in a different CRS
        >>> clip_raster_by_bbox('input.tif', 'clipped_wgs84.tif', (-122.5, 37.7, -122.4, 37.8),
        ...                     bbox_crs="EPSG:4326")
        'clipped_wgs84.tif'

        Clip using row/column indices
        >>> clip_raster_by_bbox('input.tif', 'clipped_pixel.tif', (50, 100, 150, 200),
        ...                     bbox_type="pixel")
        'clipped_pixel.tif'

        Clip with band selection
        >>> clip_raster_by_bbox('input.tif', 'clipped_bands.tif', (100, 200, 300, 400),
        ...                     bands=[1, 3])
        'clipped_bands.tif'
    """
    from rasterio.transform import rowcol
    from rasterio.warp import transform_bounds

    # Validate bbox_type
    if bbox_type not in ["geo", "pixel"]:
        raise ValueError("bbox_type must be either 'geo' or 'pixel'")

    # Validate bbox
    if len(bbox) != 4:
        raise ValueError("bbox must contain exactly 4 values")

    # Open the source raster
    with rasterio.open(input_raster) as src:
        # Get the source CRS
        src_crs = src.crs

        # Handle different bbox types
        if bbox_type == "geo":
            minx, miny, maxx, maxy = bbox

            # Validate geographic bbox
            if minx >= maxx or miny >= maxy:
                raise ValueError(
                    "Invalid geographic bbox. Expected (minx, miny, maxx, maxy) where minx < maxx and miny < maxy"
                )

            # If bbox_crs is provided and different from the source CRS, transform the bbox
            if bbox_crs is not None and bbox_crs != src_crs:
                try:
                    # Transform bbox coordinates from bbox_crs to src_crs
                    minx, miny, maxx, maxy = transform_bounds(
                        bbox_crs, src_crs, minx, miny, maxx, maxy
                    )
                except (ValueError, RuntimeError) as e:
                    raise ValueError(
                        f"Failed to transform bbox from {bbox_crs} to {src_crs}: {str(e)}"
                    )

            # A rotated footprint and a bbox must overlap on both sets of
            # axes. The window intersection below checks only rows and columns.
            if src.transform.b or src.transform.d:
                left, bottom, right, top = src.bounds
                if maxx <= left or minx >= right or maxy <= bottom or miny >= top:
                    raise ValueError(
                        "Bounding box does not intersect the raster extent"
                    )

            # Calculate the pixel window from geographic coordinates, clamp to
            # the raster extent first, then snap the clamped edges outward
            # (floor start, ceil stop) so partial edge overlaps are preserved
            # and read shapes always match the output metadata and transform.
            # src.window checks axis signs before transforming the corners,
            # which rejects ordered map bounds on south-up or flipped grids.
            rows, cols = rowcol(
                src.transform,
                [minx, maxx, maxx, minx],
                [maxy, maxy, miny, miny],
                op=float,
            )
            window = Window(
                min(cols), min(rows), max(cols) - min(cols), max(rows) - min(rows)
            )
            full_window = Window(0, 0, src.width, src.height)
            try:
                clamped = window.intersection(full_window)
            except rasterio.errors.WindowError as e:
                raise ValueError(
                    "Bounding box does not intersect the raster extent"
                ) from e

            if clamped.width <= 0 or clamped.height <= 0:
                raise ValueError("Bounding box does not intersect the raster extent")

            col_start = max(0, int(math.floor(clamped.col_off)))
            row_start = max(0, int(math.floor(clamped.row_off)))
            col_stop = min(src.width, int(math.ceil(clamped.col_off + clamped.width)))
            row_stop = min(src.height, int(math.ceil(clamped.row_off + clamped.height)))
            window = Window(
                col_start,
                row_start,
                col_stop - col_start,
                row_stop - row_start,
            )

        else:  # bbox_type == "pixel"
            min_row, min_col, max_row, max_col = bbox

            # Validate pixel bbox
            if min_row >= max_row or min_col >= max_col:
                raise ValueError(
                    "Invalid pixel bbox. Expected (min_row, min_col, max_row, max_col) where min_row < max_row and min_col < max_col"
                )

            if (
                min_row < 0
                or min_col < 0
                or max_row > src.height
                or max_col > src.width
            ):
                raise ValueError(
                    f"Pixel indices out of bounds. Raster dimensions are {src.height} rows x {src.width} columns"
                )

            # Create a window from pixel coordinates
            window = Window(min_col, min_row, max_col - min_col, max_row - min_row)

        # Get window dimensions
        window_width = int(window.width)
        window_height = int(window.height)

        # Check if the window is valid
        if window_width <= 0 or window_height <= 0:
            raise ValueError("Bounding box results in an empty window")

        # Handle band selection
        if bands is None:
            # Use all bands
            bands_to_read = list(range(1, src.count + 1))
        else:
            # Validate band indices
            if not all(1 <= b <= src.count for b in bands):
                raise ValueError(f"Band indices must be between 1 and {src.count}")
            bands_to_read = bands

        # Calculate new transform directly from the snapped window so pixel
        # scale and alignment match the source raster exactly.
        new_transform = src.window_transform(window)

        # Create a metadata dictionary for the output
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "height": window_height,
                "width": window_width,
                "transform": new_transform,
                "count": len(bands_to_read),
            }
        )
        # The source driver may be VRT (read-only) or JPEG 2000 (lossy)
        _use_driver_for_output(out_meta, output_raster)

        # Read the data for the selected bands
        data = []
        for band_idx in bands_to_read:
            band_data = src.read(band_idx, window=window)
            data.append(band_data)

        # Stack the bands into a single array
        if len(data) > 1:
            clipped_data = np.stack(data)
        else:
            clipped_data = data[0][np.newaxis, :, :]

        # Write the output raster
        with rasterio.open(output_raster, "w", **out_meta) as dst:
            dst.write(clipped_data)

    return output_raster


def raster_to_vector(
    raster_path: str,
    output_path: Optional[str] = None,
    threshold: float = 0,
    min_area: float = 10,
    simplify_tolerance: Optional[float] = None,
    class_values: Optional[List[int]] = None,
    attribute_name: str = "class",
    unique_attribute_value: bool = False,
    output_format: str = "geojson",
    plot_result: bool = False,
) -> gpd.GeoDataFrame:
    """
    Convert a raster label mask to vector polygons.

    Args:
        raster_path (str): Path to the input raster file (e.g., GeoTIFF).
        output_path (str): Path to save the output vector file. If None, returns GeoDataFrame without saving.
        threshold (int/float): Pixel values greater than this threshold will be vectorized.
        min_area (float): Minimum polygon area in square map units to keep.
        simplify_tolerance (float): Tolerance for geometry simplification. None for no simplification.
        class_values (list): Specific pixel values to vectorize. If None, all values > threshold are vectorized.
        attribute_name (str): Name of the attribute field for the class values.
        unique_attribute_value (bool): Whether to generate unique values for each shape within a class.
        output_format (str): Format for output file - 'geojson', 'shapefile', 'gpkg'.
            Auto-detected from the file extension of output_path when possible.
        plot_result (bool): Whether to plot the resulting polygons overlaid on the raster.

    Returns:
        geopandas.GeoDataFrame: A GeoDataFrame containing the vectorized polygons.
    """
    # Open the raster file
    with rasterio.open(raster_path) as src:
        # Read the data
        data = src.read(1)

        # Get metadata
        transform = src.transform
        crs = src.crs

        # Check if CRS is geographic (area in sq degrees, not sq meters)
        is_geographic = crs is not None and crs.is_geographic

        # Initialize list to store features
        all_features = []

        # An explicit mask can override nodata in GDAL. Exclude both.
        valid_mask = src.read_masks(1) > 0
        if src.nodata is not None:
            valid_mask &= data != src.nodata
        if np.issubdtype(data.dtype, np.floating):
            valid_mask &= ~np.isnan(data)

        if class_values is not None:
            # Create a mask for each specified class value and vectorize per class
            masks = {val: ((data == val) & valid_mask) for val in class_values}
            shape_count = 1
            for class_val in class_values:
                mask = masks[class_val]
                for geom, value in features.shapes(
                    mask.astype(np.uint8), mask=mask, transform=transform
                ):
                    geom = shape(geom)
                    if not is_geographic and geom.area < min_area:
                        continue
                    if simplify_tolerance is not None:
                        geom = geom.simplify(simplify_tolerance)
                    if unique_attribute_value:
                        all_features.append(
                            {
                                "geometry": geom,
                                attribute_name: shape_count,
                            }
                        )
                    else:
                        all_features.append(
                            {"geometry": geom, attribute_name: class_val}
                        )
                    shape_count += 1
        else:
            # No class_values specified: vectorize all pixels above threshold.
            # Pass an integer array when pixel values above threshold are
            # discrete integer labels (including Float32/Float64 label masks)
            # so adjacent regions with distinct labels stay separate; for
            # continuous floating-point probability masks, vectorize
            # binary_mask so values in (0, 1) are not truncated to 0.
            binary_mask_bool = (data > threshold) & valid_mask
            binary_mask = binary_mask_bool.astype(np.uint8)
            if np.issubdtype(data.dtype, np.floating):
                above_vals = data[binary_mask_bool]
                i32_info = np.iinfo(np.int32)
                if (
                    above_vals.size > 0
                    and np.all(np.isfinite(above_vals))
                    and float(above_vals.min()) >= i32_info.min
                    and float(above_vals.max()) <= i32_info.max
                    and np.all(np.isclose(above_vals, np.rint(above_vals)))
                    and np.all(np.rint(above_vals) != 0)
                ):
                    safe_vals = np.where(binary_mask_bool, data, 0.0)
                    shape_source = np.rint(safe_vals).astype(np.int32)
                else:
                    shape_source = binary_mask
            else:
                shape_source = data.astype(np.int32)
            shape_count = 1
            for geom, value in features.shapes(
                shape_source, mask=binary_mask, transform=transform
            ):
                class_val = int(value)
                if class_val == 0:
                    continue
                geom = shape(geom)
                if not is_geographic and geom.area < min_area:
                    continue
                if simplify_tolerance is not None:
                    geom = geom.simplify(simplify_tolerance)
                if unique_attribute_value:
                    all_features.append({"geometry": geom, attribute_name: shape_count})
                else:
                    all_features.append({"geometry": geom, attribute_name: class_val})
                shape_count += 1

        # Create GeoDataFrame
        if all_features:
            gdf = gpd.GeoDataFrame(all_features, crs=crs)
        else:
            logger.warning("No features were extracted from the raster.")
            # Return empty GeoDataFrame with correct CRS
            gdf = gpd.GeoDataFrame([], geometry=[], crs=crs)

        # For geographic CRS, filter by area using a projected CRS
        if is_geographic and min_area > 0 and len(gdf) > 0:
            utm_crs = gdf.estimate_utm_crs()
            projected_area = gdf.to_crs(utm_crs).geometry.area
            gdf = gdf[projected_area >= min_area].reset_index(drop=True)

        # Save to file if requested
        if output_path is not None:
            # Auto-detect output_format from file extension when not explicitly set
            ext = os.path.splitext(output_path)[1].lower()
            if ext == ".gpkg":
                output_format = "gpkg"
            elif ext == ".shp":
                output_format = "shapefile"
            elif ext in (".geojson", ".json"):
                output_format = "geojson"

            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

            # Save to file based on format
            if output_format.lower() == "geojson":
                gdf.to_file(output_path, driver="GeoJSON")
            elif output_format.lower() == "shapefile":
                gdf.to_file(output_path)
            elif output_format.lower() == "gpkg":
                gdf.to_file(output_path, driver="GPKG")
            else:
                raise ValueError(f"Unsupported output format: {output_format}")

            logger.info("Vectorized data saved to %s", output_path)

        # Plot result if requested
        if plot_result:
            fig, ax = plt.subplots(figsize=(12, 12))

            # Plot raster
            raster_img = src.read()
            if raster_img.shape[0] == 1:
                plt.imshow(raster_img[0], cmap="viridis", alpha=0.7)
            else:
                # Use first 3 bands for RGB display
                rgb = raster_img[:3].transpose(1, 2, 0)
                # Normalize for display
                rgb = np.clip(rgb / rgb.max(), 0, 1)
                plt.imshow(rgb)

            # Plot vector boundaries
            if not gdf.empty:
                gdf.plot(ax=ax, facecolor="none", edgecolor="red", linewidth=2)

            plt.title("Raster with Vectorized Boundaries")
            plt.axis("off")
            plt.tight_layout()
            plt.show()

        return gdf


def raster_to_vector_batch(
    input_dir: str,
    output_dir: str,
    pattern: str = "*.tif",
    threshold: float = 0,
    min_area: float = 10,
    simplify_tolerance: Optional[float] = None,
    class_values: Optional[List[int]] = None,
    attribute_name: str = "class",
    output_format: str = "geojson",
    merge_output: bool = False,
    merge_filename: str = "merged_vectors",
) -> Optional[gpd.GeoDataFrame]:
    """
    Batch convert multiple raster files to vector polygons.

    Args:
        input_dir (str): Directory containing input raster files.
        output_dir (str): Directory to save output vector files.
        pattern (str): Pattern to match raster files (e.g., '*.tif').
        threshold (int/float): Pixel values greater than this threshold will be vectorized.
        min_area (float): Minimum polygon area in square map units to keep.
        simplify_tolerance (float): Tolerance for geometry simplification. None for no simplification.
        class_values (list): Specific pixel values to vectorize. If None, all values > threshold are vectorized.
        attribute_name (str): Name of the attribute field for the class values.
        output_format (str): Format for output files - 'geojson', 'shapefile', 'gpkg'.
        merge_output (bool): Whether to merge all output vectors into a single file.
        merge_filename (str): Filename for the merged output (without extension).

    Returns:
        geopandas.GeoDataFrame or None: If merge_output is True, returns the merged GeoDataFrame.
    """
    import glob

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Get list of raster files
    raster_files = glob.glob(os.path.join(input_dir, pattern))

    if not raster_files:
        logger.warning("No files matching pattern '%s' found in %s", pattern, input_dir)
        return None

    logger.info("Found %d raster files to process", len(raster_files))

    # Process each raster file
    gdfs = []
    for raster_file in tqdm(raster_files, desc="Processing rasters"):
        # Get output filename
        base_name = os.path.splitext(os.path.basename(raster_file))[0]
        if output_format.lower() == "geojson":
            out_file = os.path.join(output_dir, f"{base_name}.geojson")
        elif output_format.lower() == "shapefile":
            out_file = os.path.join(output_dir, f"{base_name}.shp")
        elif output_format.lower() == "gpkg":
            out_file = os.path.join(output_dir, f"{base_name}.gpkg")
        else:
            raise ValueError(f"Unsupported output format: {output_format}")

        # Convert raster to vector
        if merge_output:
            # Don't save individual files if merging
            gdf = raster_to_vector(
                raster_file,
                output_path=None,
                threshold=threshold,
                min_area=min_area,
                simplify_tolerance=simplify_tolerance,
                class_values=class_values,
                attribute_name=attribute_name,
            )

            # Add filename as attribute
            if not gdf.empty:
                gdf["source_file"] = base_name
                gdfs.append(gdf)
        else:
            # Save individual files
            raster_to_vector(
                raster_file,
                output_path=out_file,
                threshold=threshold,
                min_area=min_area,
                simplify_tolerance=simplify_tolerance,
                class_values=class_values,
                attribute_name=attribute_name,
                output_format=output_format,
            )

    # Merge output if requested
    if merge_output and gdfs:
        target_crs = gdfs[0].crs
        aligned_gdfs = []
        for gdf in gdfs:
            if target_crs is not None and gdf.crs is not None and gdf.crs != target_crs:
                aligned_gdfs.append(gdf.to_crs(target_crs))
            else:
                aligned_gdfs.append(gdf)

        merged_gdf = gpd.GeoDataFrame(
            pd.concat(aligned_gdfs, ignore_index=True), crs=target_crs
        )

        # Save merged output
        if output_format.lower() == "geojson":
            merged_file = os.path.join(output_dir, f"{merge_filename}.geojson")
            merged_gdf.to_file(merged_file, driver="GeoJSON")
        elif output_format.lower() == "shapefile":
            merged_file = os.path.join(output_dir, f"{merge_filename}.shp")
            merged_gdf.to_file(merged_file)
        elif output_format.lower() == "gpkg":
            merged_file = os.path.join(output_dir, f"{merge_filename}.gpkg")
            merged_gdf.to_file(merged_file, driver="GPKG")

        logger.info("Merged vector data saved to %s", merged_file)
        return merged_gdf

    return None


def _cell_count(start: float, stop: float, res: float, *, cover: bool = False) -> int:
    """Count cells of size ``res``, including a partial cell only if ``cover`` is set.

    Rounds to the nearest whole number only when the gap is within the
    floating-point error of the subtraction and division.
    If that error reaches half a cell, noise can't be told apart from a real
    remainder, so no rounding correction is applied.
    """
    res = abs(res)
    # The stacking fallback treats a reversed extent as empty.
    span = stop - start
    n = (max(0.0, span) if cover else abs(span)) / res
    nearest = round(n)
    tol = 4 * (math.ulp(start) + math.ulp(stop)) / res + 4 * math.ulp(n)
    if tol < 0.5 and abs(n - nearest) <= tol:
        return int(nearest)
    return math.ceil(n) if cover else math.floor(n)


def vector_to_raster(
    vector_path: Union[str, gpd.GeoDataFrame],
    output_path: Optional[str] = None,
    reference_raster: Optional[str] = None,
    attribute_field: Optional[str] = None,
    output_shape: Optional[Tuple[int, int]] = None,
    transform: Optional[Any] = None,
    pixel_size: Optional[float] = None,
    bounds: Optional[List[float]] = None,
    crs: Optional[str] = None,
    all_touched: bool = False,
    fill_value: Union[int, float] = 0,
    dtype: Any = np.uint8,
    nodata: Optional[Union[int, float]] = None,
    plot_result: bool = False,
) -> np.ndarray:
    """
    Convert vector data to a raster.

    Args:
        vector_path (str or GeoDataFrame): Path to the input vector file or a GeoDataFrame.
        output_path (str): Path to save the output raster file. If None, returns the array without saving.
        reference_raster (str): Path to a reference raster for dimensions, transform and CRS.
        attribute_field (str): Field name in the vector data to use for pixel values.
            If None, all vector features will be burned with value 1.
        output_shape (tuple): Shape of the output raster as (height, width).
            Required if reference_raster is not provided.
        transform (affine.Affine): Affine transformation matrix.
            Required if reference_raster is not provided.
        pixel_size (float or tuple): Pixel size (resolution) as single value or (x_res, y_res).
            Used to calculate transform if transform is not provided.
        bounds (tuple): Bounds of the output raster as (left, bottom, right, top).
            Used to calculate transform if transform is not provided.
        crs (str or CRS): Coordinate reference system of the output raster.
            Required if reference_raster is not provided.
        all_touched (bool): If True, all pixels touched by geometries will be burned in.
            If False, only pixels whose center is within the geometry will be burned in.
        fill_value (int): Value to fill the raster with before burning in features.
        dtype (numpy.dtype): Data type of the output raster.
        nodata (int): No data value for the output raster.
        plot_result (bool): Whether to plot the resulting raster.

    Returns:
        numpy.ndarray: The rasterized data array if output_path is None, else None.
    """
    # Load vector data
    if isinstance(vector_path, gpd.GeoDataFrame):
        gdf = vector_path
    else:
        gdf = gpd.read_file(vector_path)

    # Check if vector data is empty
    if gdf.empty:
        warnings.warn("The input vector data is empty. Creating an empty raster.")

    # Get CRS from vector data if not provided
    if crs is None and reference_raster is None:
        crs = gdf.crs

    # Get transform and output shape from reference raster if provided
    if reference_raster is not None:
        with rasterio.open(reference_raster) as src:
            transform = src.transform
            output_shape = src.shape
            crs = src.crs
            if nodata is None and src.nodata is not None:
                out_dtype = np.dtype(dtype)
                if np.issubdtype(out_dtype, np.integer):
                    info = np.iinfo(out_dtype)
                    if (
                        np.isfinite(src.nodata)
                        and float(src.nodata).is_integer()
                        and info.min <= src.nodata <= info.max
                    ):
                        nodata = int(src.nodata)
                elif np.issubdtype(out_dtype, np.floating):
                    finfo = np.finfo(out_dtype)
                    if (
                        np.isnan(src.nodata)
                        or np.isinf(src.nodata)
                        or (float(finfo.min) <= float(src.nodata) <= float(finfo.max))
                    ):
                        nodata = float(src.nodata)
    else:
        # Check if we have all required parameters
        if transform is None:
            if pixel_size is None or bounds is None:
                raise ValueError(
                    "Either reference_raster, transform, or both pixel_size and bounds must be provided."
                )

            # Calculate transform from pixel size and bounds
            if isinstance(pixel_size, (int, float)):
                x_res = y_res = float(pixel_size)
            else:
                x_res, y_res = pixel_size
                y_res = abs(y_res) * -1  # Convert to negative for north-up raster

            left, bottom, right, top = bounds
            transform = rasterio.transform.from_bounds(
                left,
                bottom,
                right,
                top,
                _cell_count(left, right, x_res),
                _cell_count(bottom, top, y_res),
            )

        if output_shape is None:
            # Calculate output shape from bounds and pixel size
            if bounds is None or pixel_size is None:
                raise ValueError(
                    "output_shape must be provided if reference_raster is not provided and "
                    "cannot be calculated from bounds and pixel_size."
                )

            if isinstance(pixel_size, (int, float)):
                x_res = y_res = float(pixel_size)
            else:
                x_res, y_res = pixel_size

            left, bottom, right, top = bounds
            width = _cell_count(left, right, x_res)
            height = _cell_count(bottom, top, y_res)
            output_shape = (height, width)

    # Ensure CRS is set
    if crs is None:
        raise ValueError(
            "CRS must be provided either directly, from reference_raster, or from input vector data."
        )

    # Reproject vector data if its CRS doesn't match the output CRS
    if gdf.crs != crs:
        logger.info("Reprojecting vector data from %s to %s", gdf.crs, crs)
        gdf = gdf.to_crs(crs)

    # Create empty raster filled with fill_value
    raster_data = np.full(output_shape, fill_value, dtype=dtype)

    # Validate attribute_field before burning
    if attribute_field is not None and attribute_field not in gdf.columns:
        raise ValueError(
            f"Attribute field '{attribute_field}' not found in vector data. "
            f"Available columns: {list(gdf.columns)}"
        )

    # Burn vector features into raster
    if not gdf.empty:
        # Prepare shapes for burning
        if attribute_field is not None:
            # Use attribute field for values
            shapes = [
                (geom, value) for geom, value in zip(gdf.geometry, gdf[attribute_field])
            ]
        else:
            # Burn with value 1
            shapes = [(geom, 1) for geom in gdf.geometry]

        # Burn shapes into raster
        burned = features.rasterize(
            shapes=shapes,
            out_shape=output_shape,
            transform=transform,
            fill=fill_value,
            all_touched=all_touched,
            dtype=dtype,
        )

        # Update raster data
        raster_data = burned

    # Save raster if output path is provided
    if output_path is not None:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # Define metadata
        metadata = {
            "driver": "GTiff",
            "height": output_shape[0],
            "width": output_shape[1],
            "count": 1,
            "dtype": raster_data.dtype,
            "crs": crs,
            "transform": transform,
        }

        # Add nodata value if provided
        if nodata is not None:
            metadata["nodata"] = nodata

        # Write raster
        with rasterio.open(output_path, "w", **metadata) as dst:
            dst.write(raster_data, 1)

        logger.info("Rasterized data saved to %s", output_path)

    # Plot result if requested
    if plot_result:
        fig, ax = plt.subplots(figsize=(10, 10))

        # Plot raster
        im = ax.imshow(raster_data, cmap="viridis")
        plt.colorbar(im, ax=ax, label=attribute_field if attribute_field else "Value")

        # Plot vector boundaries for reference
        if output_path is not None:
            # Get the extent of the raster
            with rasterio.open(output_path) as src:
                bounds = src.bounds
                raster_bbox = box(*bounds)
        else:
            # Calculate extent from transform and shape
            height, width = output_shape
            left, top = transform * (0, 0)
            right, bottom = transform * (width, height)
            raster_bbox = box(left, bottom, right, top)

        # Clip vector to raster extent for clarity in plot
        if not gdf.empty:
            gdf_clipped = gpd.clip(gdf, raster_bbox)
            if not gdf_clipped.empty:
                gdf_clipped.boundary.plot(ax=ax, color="red", linewidth=1)

        plt.title("Rasterized Vector Data")
        plt.tight_layout()
        plt.show()

    return raster_data


def batch_vector_to_raster(
    vector_path,
    output_dir,
    attribute_field=None,
    reference_rasters=None,
    bounds_list=None,
    output_filename_pattern="{vector_name}_{index}",
    pixel_size=1.0,
    all_touched=False,
    fill_value=0,
    dtype=np.uint8,
    nodata=None,
) -> List[str]:
    """
    Batch convert vector data to multiple rasters based on different extents or reference rasters.

    Args:
        vector_path (str or GeoDataFrame): Path to the input vector file or a GeoDataFrame.
        output_dir (str): Directory to save output raster files.
        attribute_field (str): Field name in the vector data to use for pixel values.
        reference_rasters (list): List of paths to reference rasters for dimensions, transform and CRS.
        bounds_list (list): List of bounds tuples (left, bottom, right, top) to use if reference_rasters not provided.
        output_filename_pattern (str): Pattern for output filenames.
            Can include {vector_name} and {index} placeholders.
        pixel_size (float or tuple): Pixel size to use if reference_rasters not provided.
        all_touched (bool): If True, all pixels touched by geometries will be burned in.
        fill_value (int): Value to fill the raster with before burning in features.
        dtype (numpy.dtype): Data type of the output raster.
        nodata (int): No data value for the output raster.

    Returns:
        List[str]: List of paths to the created raster files.
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Load vector data if it's a path
    if isinstance(vector_path, str):
        gdf = gpd.read_file(vector_path)
        vector_name = os.path.splitext(os.path.basename(vector_path))[0]
    else:
        gdf = vector_path
        vector_name = "vector"

    # Check input parameters
    if reference_rasters is None and bounds_list is None:
        raise ValueError("Either reference_rasters or bounds_list must be provided.")

    # Use reference_rasters if provided, otherwise use bounds_list
    if reference_rasters is not None:
        sources = reference_rasters
        is_raster_reference = True
    else:
        sources = bounds_list
        is_raster_reference = False

    # Create output filenames
    output_files = []

    # Process each source (reference raster or bounds)
    for i, source in enumerate(tqdm(sources, desc="Processing")):
        # Generate output filename
        output_filename = output_filename_pattern.format(
            vector_name=vector_name, index=i
        )
        if not output_filename.endswith(".tif"):
            output_filename += ".tif"
        output_path = os.path.join(output_dir, output_filename)

        if is_raster_reference:
            # Use reference raster
            vector_to_raster(
                vector_path=gdf,
                output_path=output_path,
                reference_raster=source,
                attribute_field=attribute_field,
                all_touched=all_touched,
                fill_value=fill_value,
                dtype=dtype,
                nodata=nodata,
            )
        else:
            # Use bounds
            vector_to_raster(
                vector_path=gdf,
                output_path=output_path,
                bounds=source,
                pixel_size=pixel_size,
                attribute_field=attribute_field,
                all_touched=all_touched,
                fill_value=fill_value,
                dtype=dtype,
                nodata=nodata,
            )

        output_files.append(output_path)

    return output_files


def _mask_outlines(mask: np.ndarray, offset: Tuple[int, int] = (0, 0)) -> List[Polygon]:
    """Outer outlines of the foreground of ``mask``, traced along pixel edges.

    Holes and any islands inside them are filled before tracing, matching
    ``cv2.findContours`` with ``RETR_EXTERNAL``, and 4-connectivity is used so
    corner-touching blocks stay valid polygons instead of self-touching rings.
    The coordinates are pixel corners (column, row) shifted by ``offset``, so a
    block of ``n`` by ``m`` pixels has an area of ``n * m``. Map them to the
    raster's coordinates with its affine transform.

    Args:
        mask: 2D array; non-zero pixels are foreground.
        offset: ``(column, row)`` of the mask's top-left pixel in the full image.

    Returns:
        List of valid shapely Polygons in pixel coordinates.
    """
    binary = np.asarray(mask) != 0
    if not binary.any():
        return []
    filled = np.ascontiguousarray(binary_fill_holes(binary))
    return [
        Polygon(shape(geom).exterior)
        for geom, _ in features.shapes(
            filled.astype(np.uint8),
            mask=filled,
            connectivity=4,
            transform=rasterio.Affine.translation(*offset),
        )
    ]


def masks_to_vector(
    mask_path: str,
    output_path: Optional[str] = None,
    simplify_tolerance: float = 1.0,
    mask_threshold: float = 0.5,
    min_object_area: int = 100,
    max_object_area: Optional[int] = None,
    nms_iou_threshold: float = 0.5,
) -> gpd.GeoDataFrame:
    """
    Convert a building mask GeoTIFF to vector polygons and save as a vector dataset.

    Args:
        mask_path: Path to the building masks GeoTIFF
        output_path: Path to save the output GeoJSON (default: mask_path with .geojson extension)
        simplify_tolerance: Tolerance for polygon simplification (default: self.simplify_tolerance)
        mask_threshold: Threshold for mask binarization (default: 0.5). The
            mask value scale is auto-detected from finite pixels: if the
            maximum finite pixel value is <= 1.0, the mask is treated as a
            [0, 1] mask and compared directly against ``mask_threshold``;
            otherwise, thresholds <= 1.0 are scaled by 255 for [0, 255]
            masks while thresholds > 1.0 are used directly.
        min_object_area: Minimum area in pixels to keep a building (default: self.min_object_area)
        max_object_area: Maximum area in pixels to keep a building (default: self.max_object_area)
        nms_iou_threshold: IoU threshold for non-maximum suppression (default: self.nms_iou_threshold)

    Returns:
        Any: GeoDataFrame with building footprints
    """
    import cv2  # Lazy import to avoid QGIS opencv conflicts

    # Set default output path if not provided
    # if output_path is None:
    #     output_path = os.path.splitext(mask_path)[0] + ".geojson"

    logger.info("Converting mask to GeoJSON with parameters:")
    logger.info("- Mask threshold: %s", mask_threshold)
    logger.info("- Min building area: %s", min_object_area)
    logger.info("- Simplify tolerance: %s", simplify_tolerance)
    logger.info("- NMS IoU threshold: %s", nms_iou_threshold)

    # Open the mask raster
    with rasterio.open(mask_path) as src:
        # Read the mask data
        mask_data = src.read(1)
        transform = src.transform
        crs = src.crs

        # Print mask statistics
        logger.info("Mask dimensions: %s", mask_data.shape)
        logger.info("Mask value range: %s to %s", mask_data.min(), mask_data.max())

        # Build validity mask excluding rasterio dataset mask, nodata, and non-finite pixels
        valid_mask = (src.read_masks(1) > 0) & np.isfinite(mask_data)
        if src.nodata is not None and not (
            isinstance(src.nodata, (float, np.floating)) and np.isnan(src.nodata)
        ):
            valid_mask &= mask_data != src.nodata

        # Prepare for connected component analysis
        # Detect mask value scale from valid pixels so [0, 1] masks compare
        # directly to mask_threshold and [0, 255] masks scale thresholds in
        # [0, 1] by 255.
        valid_vals = mask_data[valid_mask]
        mask_max = float(valid_vals.max()) if valid_vals.size > 0 else 0.0
        if mask_max <= 1.0:
            effective_threshold = mask_threshold
        elif mask_threshold <= 1.0:
            effective_threshold = mask_threshold * 255
        else:
            effective_threshold = mask_threshold
        binary_mask = (valid_mask & (mask_data > effective_threshold)).astype(np.uint8)

        # Apply morphological operations for better results (optional)
        kernel = np.ones((3, 3), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_mask, connectivity=8
        )

        logger.info(
            "Found %d potential buildings", num_labels - 1
        )  # Subtract 1 for background

        # Create list to store polygons and confidence values
        all_polygons = []
        all_confidences = []

        # Process each component (skip the first one which is background)
        for i in tqdm(range(1, num_labels)):
            # Extract this building
            area = stats[i, cv2.CC_STAT_AREA]

            # Skip if too small
            if area < min_object_area:
                continue

            # Skip if too large
            if max_object_area is not None and area > max_object_area:
                continue

            # Extract tight bounding-box slice for this component
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            building_mask = (labels[y0 : y0 + h, x0 : x0 + w] == i).astype(np.uint8)

            # Trace pixel edges (not pixel centres) so footprints cover whole
            # pixels. Keep only the outer ring, as RETR_EXTERNAL did before.
            # Work in full-image pixel coordinates and apply the affine last.
            for shapely_poly in _mask_outlines(building_mask, offset=(x0, y0)):
                if shapely_poly.area < min_object_area or (
                    max_object_area is not None and shapely_poly.area > max_object_area
                ):
                    continue
                try:
                    # Simplify outlines with many points (tolerance is in pixels)
                    if (
                        len(shapely_poly.exterior.coords) > 50
                        and simplify_tolerance > 0
                    ):
                        shapely_poly = shapely_poly.simplify(simplify_tolerance)

                    shapely_poly = affine_transform(
                        shapely_poly,
                        [
                            transform.a,
                            transform.b,
                            transform.d,
                            transform.e,
                            transform.c,
                            transform.f,
                        ],
                    )

                    if shapely_poly.is_valid and shapely_poly.area > 0:
                        all_polygons.append(shapely_poly)

                        # Calculate "confidence" as normalized size
                        # This is a proxy since we don't have model confidence scores
                        normalized_size = min(1.0, area / 1000)  # Cap at 1.0
                        all_confidences.append(normalized_size)
                except (ValueError, TypeError) as e:
                    logger.error("Error creating polygon: %s", e)

        logger.info("Created %d valid polygons", len(all_polygons))

        # Create GeoDataFrame
        if not all_polygons:
            logger.warning("No valid polygons found")
            empty_gdf = gpd.GeoDataFrame(
                {"geometry": [], "confidence": [], "class": []}, crs=crs
            )
            if output_path is not None:
                os.makedirs(
                    os.path.dirname(os.path.abspath(output_path)), exist_ok=True
                )
                empty_gdf.to_file(output_path)
            return empty_gdf

        gdf = gpd.GeoDataFrame(
            {
                "geometry": all_polygons,
                "confidence": all_confidences,
                "class": 1,  # Building class
            },
            crs=crs,
        )

        def filter_overlapping_polygons(gdf, **kwargs):
            """
            Filter overlapping polygons using non-maximum suppression.

            Args:
                gdf: GeoDataFrame with polygons
                **kwargs: Optional parameters:
                    nms_iou_threshold: IoU threshold for filtering

            Returns:
                Filtered GeoDataFrame
            """
            if len(gdf) <= 1:
                return gdf

            # Get parameters from kwargs or use instance defaults
            iou_threshold = kwargs.get("nms_iou_threshold", nms_iou_threshold)

            # Sort by confidence
            gdf = gdf.sort_values("confidence", ascending=False).copy()

            # Fix any invalid geometries
            gdf["geometry"] = gdf["geometry"].apply(
                lambda geom: geom.buffer(0) if not geom.is_valid else geom
            )

            sindex = gdf.sindex
            keep_indices = []
            polygons = gdf.geometry.values
            n_polys = len(polygons)
            suppressed = np.zeros(n_polys, dtype=bool)

            for i in range(n_polys):
                if suppressed[i]:
                    continue

                keep_indices.append(i)
                poly_i = polygons[i]
                if poly_i is None or poly_i.is_empty or not poly_i.is_valid:
                    continue

                poly_i_area = poly_i.area
                candidates = sindex.query(poly_i, predicate="intersects")
                for j in candidates:
                    if j <= i or suppressed[j]:
                        continue
                    poly_j = polygons[j]
                    if poly_j is None or poly_j.is_empty or not poly_j.is_valid:
                        continue

                    # Calculate IoU
                    try:
                        intersection = poly_i.intersection(poly_j).area
                        union = poly_i_area + poly_j.area - intersection
                        iou = intersection / union if union > 0 else 0

                        if iou > iou_threshold:
                            suppressed[j] = True
                    except (ValueError, TypeError):
                        # Skip on topology exceptions
                        continue

            return gdf.iloc[keep_indices]

        # Apply non-maximum suppression to remove overlapping polygons
        gdf = filter_overlapping_polygons(gdf, nms_iou_threshold=nms_iou_threshold)

        logger.info("Final building count after filtering: %d", len(gdf))

        # Save to file
        if output_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            gdf.to_file(output_path)
            logger.info("Saved %d building footprints to %s", len(gdf), output_path)

        return gdf


def read_vector(
    source: str, layer: Optional[str] = None, **kwargs: Any
) -> gpd.GeoDataFrame:
    """Reads vector data from various formats including GeoParquet.

    This function dynamically determines the file type based on extension
    and reads it into a GeoDataFrame. It supports both local files and HTTP/HTTPS URLs.

    Args:
        source: String path to the vector file or URL.
        layer: String or integer specifying which layer to read from multi-layer
            files (only applicable for formats like GPKG, GeoJSON, etc.).
            Defaults to None.
        **kwargs: Additional keyword arguments to pass to the underlying reader.

    Returns:
        geopandas.GeoDataFrame: A GeoDataFrame containing the vector data.

    Raises:
        ValueError: If the file format is not supported or source cannot be accessed.

    Examples:
        Read a local shapefile
        >>> gdf = read_vector("path/to/data.shp")
        >>>
        Read a GeoParquet file from URL
        >>> gdf = read_vector("https://example.com/data.parquet")
        >>>
        Read a specific layer from a GeoPackage
        >>> gdf = read_vector("path/to/data.gpkg", layer="layer_name")
    """

    import urllib.parse

    # Determine if source is a URL or local file
    parsed_url = urllib.parse.urlparse(source)
    is_url = parsed_url.scheme in ["http", "https"]

    # If it's a local file, check if it exists
    if not is_url and not os.path.exists(source):
        raise ValueError(f"File does not exist: {source}")

    # Get file extension (strip query parameters from URLs)
    path_for_ext = parsed_url.path if is_url else source
    _, ext = os.path.splitext(path_for_ext)
    ext = ext.lower()

    # Handle GeoParquet files
    if ext in [".parquet", ".pq", ".geoparquet"]:
        return gpd.read_parquet(source, **kwargs)

    # Handle common vector formats
    if ext in [".shp", ".geojson", ".json", ".gpkg", ".gml", ".kml", ".gpx"]:
        # For formats that might have multiple layers
        if ext in [".gpkg", ".gml"] and layer is not None:
            return gpd.read_file(source, layer=layer, **kwargs)
        return gpd.read_file(source, **kwargs)

    # For other formats, attempt to read using GeoPandas
    try:
        return gpd.read_file(source, **kwargs)
    except (OSError, ValueError) as e:
        raise ValueError(f"Could not read from source '{source}': {str(e)}")


def read_raster(
    source: str,
    band: Optional[Union[int, List[int]]] = None,
    masked: bool = True,
    **kwargs: Any,
) -> xr.DataArray:
    """Reads raster data from various formats using rioxarray.

    This function reads raster data from local files or URLs into a rioxarray
    data structure with preserved geospatial metadata.

    Args:
        source: String path to the raster file or URL.
        band: One-based integer band number or non-empty list of band numbers.
            Requires a single raster with a "band" dimension and cannot be used
            with band_as_variable=True. Defaults to None (all bands).
        masked: Boolean indicating whether to mask nodata values.
            Defaults to True.
        **kwargs: Additional keyword arguments to pass to rioxarray.open_rasterio.

    Returns:
        xarray.DataArray: A DataArray containing the raster data with geospatial
            metadata preserved.

    Raises:
        ValueError: If the file cannot be read or the band selection is invalid.

    Examples:
        Read a local GeoTIFF
        >>> raster = read_raster("path/to/data.tif")
        >>>
        Read only band 1 from a remote GeoTIFF
        >>> raster = read_raster("https://example.com/data.tif", band=1)
        >>>
        Read a raster without masking nodata values
        >>> raster = read_raster("path/to/data.tif", masked=False)
    """
    import urllib.parse

    from rasterio.errors import RasterioIOError

    # Determine if source is a URL or local file
    parsed_url = urllib.parse.urlparse(source)
    is_url = parsed_url.scheme in ["http", "https"]

    # If it's a local file, check if it exists
    if not is_url and not os.path.exists(source):
        raise ValueError(f"Raster file does not exist: {source}")

    if band is not None and kwargs.get("band_as_variable"):
        raise ValueError("Cannot select bands with band_as_variable=True.")

    try:
        # Open the raster with rioxarray
        raster = rxr.open_rasterio(source, masked=masked, **kwargs)

        if band is None:
            return raster

        try:
            if isinstance(raster, list) or "band" not in raster.sizes:
                raise ValueError(
                    "Band selection requires a single raster with a 'band' dimension."
                )
            multiple = isinstance(band, (list, tuple))
            bands = band if multiple else [band]
            count = raster.sizes["band"]
            if not bands or not all(
                isinstance(b, (int, np.integer))
                and not isinstance(b, bool)
                and 1 <= b <= count
                for b in bands
            ):
                raise ValueError(
                    f"Select at least one integer band between 1 and {count}"
                )
            indices = [b - 1 for b in bands]
            selected = raster.isel(band=indices if multiple else indices[0])
        except Exception:
            datasets = raster if isinstance(raster, list) else [raster]
            for dataset in datasets:
                dataset.close()
            raise

        # isel does not propagate the source's close callback.
        selected.set_close(raster.close)
        return selected

    except RasterioIOError as e:
        raise ValueError(f"Could not read raster from source '{source}': {str(e)}")
    except (OSError, ValueError, TypeError) as e:
        raise ValueError(f"Error reading raster data: {str(e)}")


def mosaic_geotiffs(
    input_dir: str, output_file: str, mask_file: Optional[str] = None
) -> None:
    """Create a mosaic from all GeoTIFF files as a Cloud Optimized GeoTIFF (COG).

    This function identifies all GeoTIFF files in the specified directory,
    creates a seamless mosaic with proper handling of nodata values, and saves
    as a Cloud Optimized GeoTIFF format. If a mask file is provided, the output
    will be clipped to the extent of the mask.

    Args:
        input_dir (str): Path to the directory containing GeoTIFF files.
        output_file (str): Path to the output Cloud Optimized GeoTIFF file.
        mask_file (str, optional): Path to a mask file to clip the output.
            If provided, the output will be clipped to the extent of this mask.
            Defaults to None.

    Returns:
        bool: True if the mosaic was created successfully, False otherwise.

    Examples:
        >>> mosaic_geotiffs('naip', 'merged_naip.tif')
        True
        >>> mosaic_geotiffs('naip', 'merged_naip.tif', 'boundary.tif')
        True
    """
    import glob

    from osgeo import gdal

    gdal.UseExceptions()
    # Get all tif files in the directory
    tif_files = glob.glob(os.path.join(input_dir, "*.tif"))

    if not tif_files:
        logger.warning("No GeoTIFF files found in the specified directory.")
        return False

    # Analyze the first input file to determine compression and nodata settings
    ds = gdal.Open(tif_files[0])
    if ds is None:
        logger.error("Unable to open %s", tif_files[0])
        return False

    # Get driver metadata from the first file
    driver = ds.GetDriver()
    creation_options = []

    # Check compression type
    metadata = ds.GetMetadata("IMAGE_STRUCTURE")
    if "COMPRESSION" in metadata:
        compression = metadata["COMPRESSION"]
        creation_options.append(f"COMPRESS={compression}")
    else:
        # Default compression if none detected
        creation_options.append("COMPRESS=LZW")

    # Add COG-specific creation options
    creation_options.extend(["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512"])

    # Check for nodata value and data type in the first band of the first file
    band = ds.GetRasterBand(1)
    has_nodata = band.GetNoDataValue() is not None
    nodata_value = band.GetNoDataValue() if has_nodata else None
    real_float_dtypes = {
        gdal.GDT_Float32,
        gdal.GDT_Float64,
    }
    if hasattr(gdal, "GDT_Float16"):
        real_float_dtypes.add(gdal.GDT_Float16)
    is_real_float_raster = band.DataType in real_float_dtypes
    cog_predictor = "PREDICTOR=3" if is_real_float_raster else "PREDICTOR=2"

    # Close the dataset
    ds = None

    output_dir = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(output_dir, exist_ok=True)

    # Create temporary intermediates inside an isolated directory on the output volume
    with tempfile.TemporaryDirectory(dir=output_dir) as tmpdir:
        vrt_path = os.path.join(tmpdir, "temp_mosaic.vrt")

        # Build VRT from input files with proper nodata handling
        vrt_options = gdal.BuildVRTOptions(
            resampleAlg="nearest",
            srcNodata=nodata_value if has_nodata else None,
            VRTNodata=nodata_value if has_nodata else None,
        )
        vrt_dataset = gdal.BuildVRT(vrt_path, tif_files, options=vrt_options)

        # Close the VRT dataset to flush it to disk
        vrt_dataset = None

        # Create temp mosaic
        temp_mosaic = os.path.join(tmpdir, "temp_mosaic.tif")

        # Convert VRT to GeoTIFF with the same compression as input
        translate_options = gdal.TranslateOptions(
            format="GTiff",
            creationOptions=creation_options,
            noData=nodata_value if has_nodata else None,
        )
        gdal.Translate(temp_mosaic, vrt_path, options=translate_options)

        # Apply mask if provided
        if mask_file and os.path.exists(mask_file):
            logger.info("Clipping mosaic to mask: %s", mask_file)

            # Create a temporary clipped file
            clipped_mosaic = os.path.join(tmpdir, "clipped_mosaic.tif")

            # Open mask file
            mask_ds = gdal.Open(mask_file)
            if mask_ds is None:
                logger.error("Unable to open mask file: %s", mask_file)
                # Continue without clipping
            else:
                # Get mask extent
                mask_geotransform = mask_ds.GetGeoTransform()
                mask_projection = mask_ds.GetProjection()
                mask_ulx = mask_geotransform[0]
                mask_uly = mask_geotransform[3]
                mask_lrx = mask_ulx + (mask_geotransform[1] * mask_ds.RasterXSize)
                mask_lry = mask_uly + (mask_geotransform[5] * mask_ds.RasterYSize)

                # Close mask dataset
                mask_ds = None

                # Use warp options to clip
                warp_options = gdal.WarpOptions(
                    format="GTiff",
                    outputBounds=[mask_ulx, mask_lry, mask_lrx, mask_uly],
                    dstSRS=mask_projection,
                    creationOptions=creation_options,
                    srcNodata=nodata_value if has_nodata else None,
                    dstNodata=nodata_value if has_nodata else None,
                )

                # Apply clipping
                gdal.Warp(clipped_mosaic, temp_mosaic, options=warp_options)

                # Remove the unclipped temp mosaic and use the clipped one
                os.remove(temp_mosaic)
                temp_mosaic = clipped_mosaic

        # Create internal overviews for the temp mosaic
        ds = gdal.Open(temp_mosaic, gdal.GA_Update)
        overview_list = [2, 4, 8, 16, 32]
        ds.BuildOverviews("NEAREST", overview_list)
        ds = None  # Close the dataset to ensure overviews are written

        # Convert the temp mosaic to a proper COG
        cog_options = gdal.TranslateOptions(
            format="GTiff",
            creationOptions=[
                "TILED=YES",
                "COPY_SRC_OVERVIEWS=YES",
                "COMPRESS=DEFLATE",
                cog_predictor,
                "BLOCKXSIZE=512",
                "BLOCKYSIZE=512",
            ],
            noData=nodata_value if has_nodata else None,
        )
        gdal.Translate(output_file, temp_mosaic, options=cog_options)

    logger.info("Cloud Optimized GeoTIFF mosaic created successfully: %s", output_file)
    return True


def write_colormap(
    image: Union[str, np.ndarray],
    colormap: Union[str, Dict],
    output: Optional[str] = None,
) -> None:
    """Write a colormap to an image.

    Args:
        image: The image to write the colormap to.
        colormap: The colormap to write to the image.
        output: The output file path.
    """
    if isinstance(colormap, str):
        colormap = leafmap.get_image_colormap(colormap)
    leafmap.write_image_colormap(image, colormap, output)


def get_raster_resolution(image_path: str) -> Tuple[float, float]:
    """Get pixel resolution from the raster using rasterio.

    Args:
        image_path: The path to the raster image.

    Returns:
        A tuple of (x resolution, y resolution).
    """
    with rasterio.open(image_path) as src:
        res = src.res
    return res


def stack_bands(
    input_files: List[str],
    output_file: str,
    resolution: Optional[float] = None,
    dtype: Optional[str] = None,  # e.g., "UInt16", "Float32"
    temp_vrt: Optional[str] = None,
    overwrite: bool = False,
    compress: str = "DEFLATE",
    output_format: str = "COG",
    extra_gdal_translate_args: Optional[List[str]] = None,
) -> str:
    """
    Stack bands from multiple images into a single multi-band GeoTIFF.

    Args:
        input_files (List[str]): List of input image paths.
        output_file (str): Path to the output stacked image.
        resolution (float, optional): Output resolution. If None, inferred from first image.
        dtype (str, optional): Output data type (e.g., "UInt16", "Float32").
        temp_vrt (str, optional): Temporary VRT filename. If None, uses a temporary directory.
        overwrite (bool): Whether to overwrite the output file.
        compress (str): Compression method.
        output_format (str): GDAL output format (default is "COG").
        extra_gdal_translate_args (List[str], optional): Extra arguments for gdal_translate.
            Ignored with a warning when GDAL CLI binaries are unavailable and the
            rasterio fallback is used.

    Returns:
        str: Path to the output file.
    """
    import leafmap

    if not input_files:
        raise ValueError("No input files provided.")
    elif isinstance(input_files, str):
        input_files = leafmap.find_files(input_files, ".tif")

    if os.path.exists(output_file) and not overwrite:
        logger.info("Output file already exists: %s", output_file)
        return output_file

    # Infer resolution if not provided
    if resolution is None:
        resolution_x, resolution_y = get_raster_resolution(input_files[0])
    else:
        resolution_x = resolution_y = resolution

    _GDAL_DTYPE_MAP = {
        "byte": "uint8",
        "uint8": "uint8",
        "int8": "int8",
        "uint16": "uint16",
        "int16": "int16",
        "uint32": "uint32",
        "int32": "int32",
        "uint64": "uint64",
        "int64": "int64",
        "float32": "float32",
        "float64": "float64",
    }

    def _run_stack_rasterio() -> None:
        from rasterio.crs import CRS
        from rasterio.shutil import copy as rio_copy
        from rasterio.transform import from_origin
        from rasterio.warp import Resampling, reproject, transform_bounds

        if extra_gdal_translate_args:
            logger.warning(
                "GDAL CLI tools not found; falling back to rasterio and "
                "ignoring extra_gdal_translate_args=%s",
                extra_gdal_translate_args,
            )

        with rasterio.open(input_files[0]) as ref:
            dst_crs = ref.crs
            default_dtype = ref.dtypes[0]
            ref_nodata = ref.nodata
            min_x, min_y, max_x, max_y = ref.bounds

        total_bands = 0
        for path in input_files:
            with rasterio.open(path) as src:
                total_bands += src.count
                if src.crs and dst_crs and src.crs != dst_crs:
                    bx0, by0, bx1, by1 = transform_bounds(src.crs, dst_crs, *src.bounds)
                else:
                    bx0, by0, bx1, by1 = src.bounds
                min_x = min(min_x, bx0)
                min_y = min(min_y, by0)
                max_x = max(max_x, bx1)
                max_y = max(max_y, by1)

        res_x = abs(float(resolution_x))
        res_y = abs(float(resolution_y))
        width = max(1, _cell_count(min_x, max_x, res_x, cover=True))
        height = max(1, _cell_count(min_y, max_y, res_y, cover=True))
        dst_transform = from_origin(min_x, max_y, res_x, res_y)

        if dtype:
            out_dtype = _GDAL_DTYPE_MAP.get(dtype.lower(), dtype.lower())
        else:
            out_dtype = default_dtype
        np_dtype = np.dtype(out_dtype)

        # Preserve nodata when representable in the output dtype.
        out_nodata = None
        if ref_nodata is not None:
            if np.issubdtype(np_dtype, np.integer):
                info = np.iinfo(np_dtype)
                if (
                    math.isfinite(float(ref_nodata))
                    and info.min <= float(ref_nodata) <= info.max
                    and float(ref_nodata).is_integer()
                ):
                    out_nodata = int(ref_nodata)
            else:
                out_nodata = float(ref_nodata)

        fill_val = out_nodata if out_nodata is not None else 0
        # Rasterio's array reproject requires a CRS; use a shared local dummy
        # CRS only when both source and destination have crs=None.
        local_crs = CRS.from_epsg(3857) if dst_crs is None else dst_crs

        def _cast_band(arr: np.ndarray) -> np.ndarray:
            if arr.dtype == np_dtype:
                return arr
            if np.issubdtype(np_dtype, np.integer):
                info = np.iinfo(np_dtype)
                if np.issubdtype(arr.dtype, np.floating):
                    arr = np.nan_to_num(
                        arr, nan=float(fill_val), posinf=info.max, neginf=info.min
                    )
                return np.clip(arr, info.min, info.max).astype(np_dtype)
            return arr.astype(np_dtype)

        def _write_bands(dst: rasterio.io.DatasetWriter) -> None:
            out_band_idx = 1
            for path in input_files:
                with rasterio.open(path) as src:
                    same_grid = (
                        src.crs == dst_crs
                        and src.transform == dst_transform
                        and src.width == width
                        and src.height == height
                    )
                    for b in range(1, src.count + 1):
                        src_data = src.read(b)
                        if same_grid:
                            nodata_mask = None
                            if src.nodata is not None and src.nodata != out_nodata:
                                if np.issubdtype(src_data.dtype, np.floating) and (
                                    math.isnan(float(src.nodata))
                                ):
                                    nodata_mask = np.isnan(src_data)
                                else:
                                    nodata_mask = src_data == src.nodata
                            band_out = _cast_band(src_data)
                            if nodata_mask is not None:
                                if band_out is src_data:
                                    band_out = band_out.copy()
                                band_out[nodata_mask] = fill_val
                        else:
                            # Use native dtype when rasterio supports direct
                            # reprojection, preserving source precision and
                            # avoiding bilinear corruption on categorical bands.
                            if np_dtype in (np.int64, np.uint64):
                                band_buf = np.full(
                                    (height, width), fill_val, dtype=np.float64
                                )
                            elif np.issubdtype(src_data.dtype, np.floating) and (
                                np.issubdtype(np_dtype, np.integer)
                            ):
                                buf_dtype = (
                                    np.float64
                                    if src_data.dtype == np.float64
                                    else np.float32
                                )
                                band_buf = np.full(
                                    (height, width), fill_val, dtype=buf_dtype
                                )
                            else:
                                band_buf = np.full(
                                    (height, width), fill_val, dtype=np_dtype
                                )
                            reproject(
                                source=src_data,
                                destination=band_buf,
                                src_transform=src.transform,
                                src_crs=src.crs or local_crs,
                                src_nodata=src.nodata,
                                dst_transform=dst_transform,
                                dst_crs=local_crs,
                                dst_nodata=out_nodata,
                                resampling=Resampling.nearest,
                            )
                            band_out = _cast_band(band_buf)
                        dst.write(band_out, out_band_idx)
                        out_band_idx += 1

        parent_dir = os.path.dirname(os.path.abspath(output_file))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        base_profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": total_bands,
            "dtype": str(np_dtype),
            "crs": dst_crs,
            "transform": dst_transform,
            "compress": compress,
            "tiled": True,
        }
        if out_nodata is not None:
            base_profile["nodata"] = out_nodata

        want_cog = output_format.upper() == "COG"
        if want_cog:
            # Write band-by-band to a temporary tiled GeoTIFF to avoid holding
            # the entire multi-band stack in memory, then convert to COG.
            with tempfile.TemporaryDirectory(dir=parent_dir) as tmpdir:
                tmp_tif = os.path.join(tmpdir, "stack_tmp.tif")
                with rasterio.open(tmp_tif, "w", **base_profile) as dst:
                    _write_bands(dst)
                try:
                    rio_copy(tmp_tif, output_file, driver="COG", compress=compress)
                except rasterio.errors.RasterioIOError:
                    shutil.move(tmp_tif, output_file)
        else:
            profile = dict(base_profile)
            profile["driver"] = output_format
            if output_format.upper() != "GTIFF":
                profile.pop("tiled", None)
            with rasterio.open(output_file, "w", **profile) as dst:
                _write_bands(dst)

    def _run_stack(vrt_path: str) -> None:
        out_parent = os.path.dirname(os.path.abspath(output_file))
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)

        # Step 1: Build VRT
        vrt_cmd = ["gdalbuildvrt", "-separate", vrt_path] + input_files
        subprocess.run(vrt_cmd, check=True)

        # Step 2: Translate VRT to output GeoTIFF
        translate_cmd = [
            "gdal_translate",
            "-tr",
            str(resolution_x),
            str(resolution_y),
            vrt_path,
            output_file,
            "-of",
            output_format,
            "-co",
            f"COMPRESS={compress}",
        ]

        if dtype:
            translate_cmd.insert(1, "-ot")
            translate_cmd.insert(2, dtype)

        if extra_gdal_translate_args:
            translate_cmd += extra_gdal_translate_args

        subprocess.run(translate_cmd, check=True)

    try:
        if temp_vrt is None:
            with tempfile.TemporaryDirectory() as tmpdir:
                _run_stack(os.path.join(tmpdir, "stack.vrt"))
        else:
            _run_stack(temp_vrt)
            if os.path.exists(temp_vrt):
                os.remove(temp_vrt)
    except FileNotFoundError:
        if not (shutil.which("gdalbuildvrt") and shutil.which("gdal_translate")):
            _run_stack_rasterio()
            if temp_vrt is not None and os.path.exists(temp_vrt):
                os.remove(temp_vrt)
        else:
            raise

    return output_file


def clean_instance_mask(
    input_path: str,
    output_path: Optional[str] = None,
    min_area: int = 50,
    fill_holes: bool = True,
    max_hole_area: int = 100,
    smooth: bool = True,
    smooth_sigma: float = 1.5,
    band: int = 1,
) -> str:
    """Clean an instance segmentation mask raster.

    Removes small instances, fills holes within instances, and optionally
    smooths instance boundaries using Gaussian contour smoothing.  Unlike
    ``clean_raster`` (which is designed for semantic/classification masks),
    this function preserves the unique identity of each instance.

    The smoothing works by applying a Gaussian blur to each instance's
    binary mask and re-thresholding at 0.5, which effectively rounds
    jagged staircase edges into smooth curves.

    Args:
        input_path: Path to the input GeoTIFF instance mask where each
            non-zero pixel value is a unique instance ID.
        output_path: Path to save the cleaned GeoTIFF.  If None, a
            ``_cleaned`` suffix is appended to the input filename, and the
            extension becomes ``.tif`` for VRT, JPEG and JPEG 2000 inputs.
        min_area: Minimum area in pixels for an instance to be kept.
            Instances smaller than this are set to 0 (background).
            Defaults to 50.
        fill_holes: Whether to fill holes (background pixels fully
            enclosed within an instance) with the surrounding instance
            ID.  Defaults to True.
        max_hole_area: Maximum hole size in pixels to fill.  Holes
            larger than this are left as background.  Only used when
            ``fill_holes=True``.  Defaults to 100.
        smooth: Whether to smooth jagged instance boundaries using
            Gaussian blur and re-thresholding.  Defaults to True.
        smooth_sigma: Standard deviation for the Gaussian blur used
            in boundary smoothing.  Larger values produce smoother
            boundaries but may shrink small instances.  Defaults to 1.5.
        band: Band index to read (1-indexed).  Defaults to 1.

    Returns:
        Path to the cleaned output GeoTIFF.

    Example:
        >>> import geoai
        >>> geoai.clean_instance_mask(
        ...     "prediction.tif",
        ...     "prediction_cleaned.tif",
        ...     min_area=100,
        ...     smooth_sigma=2.0,
        ... )
    """
    from scipy import ndimage

    if output_path is None:
        name, ext = os.path.splitext(input_path)
        output_path = f"{name}_cleaned{_mask_extension(ext)}"

    with rasterio.open(input_path) as src:
        mask = src.read(band)
        profile = src.profile.copy()
        nodata_val = src.nodata

    # Work on a copy
    cleaned = mask.copy()

    # Treat nodata as background (including NaN nodata)
    if nodata_val is not None:
        if isinstance(nodata_val, (float, np.floating)) and np.isnan(nodata_val):
            cleaned[np.isnan(cleaned)] = 0
        else:
            cleaned[cleaned == nodata_val] = 0

    h, w = cleaned.shape

    def _find_id_slices(label_arr: np.ndarray, ids: np.ndarray) -> Dict[Any, Any]:
        """Return mapping from non-zero instance ID to tight bounding-box slice."""
        if ids.size == 0:
            return {}
        if (
            np.issubdtype(label_arr.dtype, np.integer)
            and int(ids.min()) > 0
            and int(ids.max()) <= 1_000_000
        ):
            raw_slices = ndimage.find_objects(label_arr)
            return {
                uid: raw_slices[int(uid) - 1]
                for uid in ids
                if int(uid) - 1 < len(raw_slices)
                and raw_slices[int(uid) - 1] is not None
            }
        # Compact remap for non-integer, sparse, or very large IDs
        sorted_ids = np.sort(ids)
        compact = np.zeros(label_arr.shape, dtype=np.int32)
        nz = label_arr != 0
        nz_vals = label_arr[nz]
        pos = np.searchsorted(sorted_ids, nz_vals)
        in_bounds = pos < sorted_ids.size
        matched = np.zeros(nz_vals.shape, dtype=bool)
        matched[in_bounds] = sorted_ids[pos[in_bounds]] == nz_vals[in_bounds]
        nz_indices = np.flatnonzero(nz)
        compact.ravel()[nz_indices[matched]] = pos[matched] + 1
        raw_slices = ndimage.find_objects(compact)
        return {
            uid: raw_slices[idx]
            for idx, uid in enumerate(sorted_ids)
            if idx < len(raw_slices) and raw_slices[idx] is not None
        }

    # Remove small instances in a single vectorized pass
    unique_ids, counts = np.unique(cleaned, return_counts=True)
    nonzero_mask = unique_ids != 0
    unique_ids = unique_ids[nonzero_mask]
    counts = counts[nonzero_mask]

    small_ids = unique_ids[counts < min_area]
    if small_ids.size > 0:
        if (
            np.issubdtype(cleaned.dtype, np.integer)
            and int(unique_ids.min()) > 0
            and int(unique_ids.max()) <= 1_000_000
        ):
            keep_lut = np.ones(int(unique_ids.max()) + 1, dtype=bool)
            keep_lut[small_ids.astype(np.int64)] = False
            cleaned = np.where(keep_lut[cleaned], cleaned, 0)
        else:
            cleaned[np.isin(cleaned, small_ids)] = 0

    kept_mask = counts >= min_area
    unique_ids = unique_ids[kept_mask]
    counts = counts[kept_mask]

    # Smooth boundaries using Gaussian blur + re-threshold per instance on
    # tight padded bounding-box slices rather than full-image scans.
    if smooth and smooth_sigma > 0 and unique_ids.size > 0:
        # Process instances from largest to smallest so that larger
        # instances get priority when smoothed boundaries overlap.
        order = np.argsort(-counts)
        sorted_ids = unique_ids[order]
        id_slices = _find_id_slices(cleaned, sorted_ids)
        pad = int(math.ceil(4.0 * smooth_sigma)) + 1

        result = np.zeros_like(cleaned)
        for uid in sorted_ids:
            slc = id_slices.get(uid)
            if slc is None:
                continue
            r0 = max(0, slc[0].start - pad)
            r1 = min(h, slc[0].stop + pad)
            c0 = max(0, slc[1].start - pad)
            c1 = min(w, slc[1].stop + pad)
            binary = (cleaned[r0:r1, c0:c1] == uid).astype(np.float64)
            blurred = ndimage.gaussian_filter(binary, sigma=smooth_sigma)
            smoothed = blurred >= 0.5
            # Only write to pixels not already claimed by a larger instance
            sub_result = result[r0:r1, c0:c1]
            sub_result[smoothed & (sub_result == 0)] = uid

        cleaned = result

    # Fill holes: find small background regions that don't touch the
    # image border and assign them to the most common neighboring instance.
    # Runs after smoothing so that any gaps introduced by smoothing are filled.
    if fill_holes:
        background = cleaned == 0
        labeled_bg, n_bg = ndimage.label(background)
        if n_bg > 0:
            bg_slices = ndimage.find_objects(labeled_bg)
            for i in range(1, n_bg + 1):
                slc = bg_slices[i - 1]
                if slc is None:
                    continue
                # Skip regions that touch the image border (real background)
                if (
                    slc[0].start == 0
                    or slc[0].stop == h
                    or slc[1].start == 0
                    or slc[1].stop == w
                ):
                    continue
                r0 = slc[0].start - 1
                r1 = slc[0].stop + 1
                c0 = slc[1].start - 1
                c1 = slc[1].stop + 1
                region = labeled_bg[r0:r1, c0:c1] == i
                if int(region.sum()) > max_hole_area:
                    continue
                # Find the most common neighboring instance ID
                dilated = ndimage.binary_dilation(region, iterations=1)
                border_pixels = dilated & ~region
                neighbor_ids = cleaned[r0:r1, c0:c1][border_pixels]
                neighbor_ids = neighbor_ids[neighbor_ids > 0]
                if len(neighbor_ids) > 0:
                    # Assign to the most frequent neighbor
                    if (
                        np.issubdtype(neighbor_ids.dtype, np.integer)
                        and int(neighbor_ids.max()) <= 1_000_000
                    ):
                        fill_id = np.bincount(neighbor_ids).argmax()
                    else:
                        vals, cnts = np.unique(neighbor_ids, return_counts=True)
                        fill_id = vals[cnts.argmax()]
                    sub_cleaned = cleaned[r0:r1, c0:c1]
                    sub_cleaned[region] = fill_id

    # Remove disconnected fragments on tight bounding-box slices: any spatially
    # disconnected component of an instance smaller than min_area is erased.
    remaining_ids = np.unique(cleaned)
    remaining_ids = remaining_ids[remaining_ids != 0]
    if remaining_ids.size > 0:
        frag_slices = _find_id_slices(cleaned, remaining_ids)
        for uid in remaining_ids:
            slc = frag_slices.get(uid)
            if slc is None:
                continue
            sub_cleaned = cleaned[slc]
            instance = sub_cleaned == uid
            labeled_parts, n_parts = ndimage.label(instance)
            if n_parts <= 1:
                continue
            # Vectorised size check via bincount (avoids per-component masks)
            sizes = np.bincount(labeled_parts.ravel())
            small_labels = np.where(sizes < min_area)[0]
            # Label 0 is background in labeled_parts, skip it
            small_labels = small_labels[small_labels > 0]
            if len(small_labels) > 0:
                remove_mask = np.isin(labeled_parts, small_labels)
                sub_cleaned[remove_mask] = 0

    # Restore nodata only for values distinct from background (0).
    if nodata_val is not None and nodata_val != 0:
        if isinstance(nodata_val, (float, np.floating)) and np.isnan(nodata_val):
            cleaned[np.isnan(mask)] = nodata_val
        else:
            cleaned[mask == nodata_val] = nodata_val

    _use_driver_for_output(profile, output_path)
    profile.update(dtype=cleaned.dtype, count=1, compress="lzw")

    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(cleaned, 1)

    return output_path


def write_cog(
    data: Union[np.ndarray, "xr.DataArray"],
    output_path: Union[str, os.PathLike],
    profile: Optional[Dict[str, Any]] = None,
    transform: Optional[Any] = None,
    crs: Optional[Any] = None,
    nodata: Optional[float] = None,
    compress: str = "DEFLATE",
    blocksize: int = 512,
    overview_resampling: str = "nearest",
    build_overviews: bool = True,
    predictor: Optional[int] = None,
    bigtiff: str = "IF_SAFER",
    **kwargs: Any,
) -> str:
    """Write a raster array or DataArray to a Cloud Optimized GeoTIFF (COG).

    Automatically selects the optimal TIFF compression predictor when
    ``predictor`` is ``None``: ``3`` (floating-point differencing) for real
    floating-point dtypes (``float16``, ``float32``, ``float64``) and ``2``
    (horizontal differencing) for integer dtypes, excluding complex types.
    Missing parent directories are created automatically and writes are
    performed atomically via a temporary file and ``os.replace``.

    Args:
        data: 2D ``(H, W)`` or 3D ``(C, H, W)`` NumPy array, or an
            ``xarray.DataArray`` with ``rio`` spatial metadata.
        output_path: Destination file path for the Cloud Optimized GeoTIFF.
        profile: Optional base rasterio profile dict. Explicit arguments
            (``transform``, ``crs``, ``nodata``) override keys in ``profile``.
        transform: Affine geotransform for the raster.
        crs: Coordinate reference system (EPSG string, WKT, or ``CRS``).
        nodata: Optional nodata value.
        compress: Compression codec (e.g., ``"DEFLATE"``, ``"LZW"``,
            ``"ZSTD"``, ``"NONE"``). Defaults to ``"DEFLATE"``.
        blocksize: Internal tile block size in pixels (must be a positive
            multiple of 16). Defaults to ``512``.
        overview_resampling: Resampling algorithm for overviews (e.g.,
            ``"nearest"``, ``"average"``, ``"bilinear"``, ``"cubic"``,
            ``"mode"``). Defaults to ``"nearest"``.
        build_overviews: Whether to generate internal overviews. Defaults to
            ``True``.
        predictor: TIFF compression predictor (``1``, ``2``, or ``3``). When
            ``None``, automatically selects ``3`` for real floating-point
            dtypes and ``2`` for integer dtypes when using a predictor-capable
            compression codec.
        bigtiff: BigTIFF creation option (``"IF_SAFER"``, ``"IF_NEEDED"``,
            ``"YES"``, ``"NO"``). Defaults to ``"IF_SAFER"``.
        **kwargs: Additional rasterio/GDAL creation options.

    Returns:
        str: Absolute or normalized path to the written COG file.

    Raises:
        ValueError: If ``data`` is not 2D or 3D, or if ``blocksize`` is invalid.
    """
    from rasterio.enums import Resampling
    from rasterio.shutil import copy as rio_copy

    if blocksize < 16 or blocksize % 16 != 0:
        raise ValueError(
            f"blocksize must be a multiple of 16 and >= 16, got {blocksize}"
        )

    # Extract array and spatial metadata from xarray.DataArray if provided
    if isinstance(data, xr.DataArray):
        if crs is None and hasattr(data, "rio"):
            try:
                crs = data.rio.crs
            except Exception:
                pass
        if transform is None and hasattr(data, "rio"):
            try:
                transform = data.rio.transform()
            except Exception:
                pass
        if nodata is None and hasattr(data, "rio"):
            try:
                nodata = data.rio.nodata
            except Exception:
                pass
        arr = np.asarray(data.values)
    else:
        arr = np.asarray(data)

    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    elif arr.ndim != 3:
        raise ValueError(
            f"Expected 2D (H, W) or 3D (C, H, W) array, got shape {arr.shape}"
        )

    count, height, width = arr.shape
    np_dtype = arr.dtype

    # Auto-select predictor: 3 for real floats, 2 for integers, None for complex
    compress_upper = (compress or "NONE").upper()
    predictor_codecs = {"DEFLATE", "LZW", "ZSTD"}
    resolved_predictor = predictor
    if resolved_predictor is None and compress_upper in predictor_codecs:
        if np.issubdtype(np_dtype, np.floating) and not np.issubdtype(
            np_dtype, np.complexfloating
        ):
            resolved_predictor = 3
        elif np.issubdtype(np_dtype, np.integer):
            resolved_predictor = 2

    # Resolve overview resampling enum
    if isinstance(overview_resampling, Resampling):
        resampling_enum = overview_resampling
        resampling_name = overview_resampling.name
    else:
        resampling_name = str(overview_resampling).lower()
        resampling_enum = getattr(Resampling, resampling_name, Resampling.nearest)

    out_path = os.fspath(output_path)
    parent_dir = os.path.dirname(os.path.abspath(out_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    # Assemble base GTiff profile
    gtiff_profile: Dict[str, Any] = dict(profile) if profile is not None else {}
    for stale_key in ("blockxsize", "blockysize", "tiled", "driver"):
        gtiff_profile.pop(stale_key, None)
    gtiff_profile.update(
        {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": count,
            "dtype": str(np_dtype),
            "tiled": True,
            "blockxsize": blocksize,
            "blockysize": blocksize,
            "compress": compress_upper,
            "bigtiff": bigtiff,
        }
    )
    if transform is not None:
        gtiff_profile["transform"] = transform
    if crs is not None:
        gtiff_profile["crs"] = crs
    if nodata is not None:
        gtiff_profile["nodata"] = nodata
    if resolved_predictor is not None:
        gtiff_profile["predictor"] = resolved_predictor

    # Extra creation options
    extra_opts = dict(kwargs)
    gtiff_profile.update(extra_opts)

    # Build overview levels list if requested
    overview_factors: List[int] = []
    if build_overviews:
        factor = 2
        min_dim = min(height, width)
        while min_dim // factor >= 2 and (
            max(height, width) // factor >= max(16, blocksize // 4) or factor <= 4
        ):
            overview_factors.append(factor)
            factor *= 2
            if factor > 64:
                break

    tmp_dir = tempfile.mkdtemp(dir=parent_dir, prefix=".geoai_cog_")
    tmp_gtiff = os.path.join(tmp_dir, "intermediate.tif")
    tmp_final = os.path.join(tmp_dir, "output_cog.tif")
    try:
        with rasterio.open(tmp_gtiff, "w", **gtiff_profile) as dst:
            dst.write(arr)
            if build_overviews and overview_factors:
                dst.build_overviews(overview_factors, resampling_enum)
                dst.update_tags(ns="rio_overview", resampling=resampling_name)

        cog_options: Dict[str, Any] = {
            "driver": "COG",
            "compress": compress_upper,
            "blocksize": blocksize,
            "bigtiff": bigtiff,
            "overview_resampling": resampling_name,
            "overviews": "AUTO" if build_overviews else "NONE",
        }
        if resolved_predictor is not None:
            cog_options["predictor"] = resolved_predictor
        cog_options.update(extra_opts)

        try:
            rio_copy(tmp_gtiff, tmp_final, **cog_options)
            target_tmp = tmp_final
        except (
            rasterio.errors.RasterioIOError,
            rasterio.errors.DriverRegistrationError,
            ValueError,
        ) as exc:
            logger.warning(
                "COG driver unavailable or failed (%s); falling back to tiled GeoTIFF with overviews.",
                exc,
            )
            target_tmp = tmp_gtiff

        os.replace(target_tmp, out_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out_path
