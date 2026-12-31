"""Geometry processing and regularization utilities."""

import logging
import math
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    import pyproj

logger = logging.getLogger(__name__)

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rioxarray as rxr
import xarray as xr
from rasterio import features
from shapely.geometry import Polygon

from ..progress import tqdm
from ._orthogonalize import orthogonalize
from .device import temp_file_path

__all__ = [
    "regularization",
    "hybrid_regularization",
    "adaptive_regularization",
    "orthogonalize",
    "region_groups",
    "regularize",
]


def _dominant_angle_histogram(coords: np.ndarray) -> Tuple[float, np.ndarray, float]:
    """Compute a length-weighted 1-degree orientation histogram over [0, 90).

    Args:
        coords: Array of exterior polygon coordinates of shape ``(N, 2)``.

    Returns:
        Tuple of ``(dominant_angle, hist, total_length)`` where ``dominant_angle``
        is in ``[0, 90)`` degrees, ``hist`` has length 90 (1-degree bins), and
        ``total_length`` is the sum of segment lengths.
    """
    segments = np.diff(coords, axis=0)
    segment_lengths = np.hypot(segments[:, 0], segments[:, 1])
    total_length = float(segment_lengths.sum())
    if total_length <= 0:
        return 0.0, np.zeros(90, dtype=float), 0.0

    angles = np.degrees(np.arctan2(segments[:, 1], segments[:, 0])) % 90.0
    bins = np.rint(angles).astype(int) % 90
    hist = np.bincount(bins, weights=segment_lengths, minlength=90)
    # Apply a circular 3-bin triangular smoothing kernel [0.5, 1.0, 0.5] so
    # peaks split across adjacent bins (including the 89/0 wrap boundary)
    # reinforce each other while exact single-angle rectangles stay centered.
    smoothed = 0.5 * np.roll(hist, 1) + hist + 0.5 * np.roll(hist, -1)
    dominant_angle = float(int(np.argmax(smoothed)))
    return dominant_angle, hist, total_length


def regularization(
    building_polygons: Union[gpd.GeoDataFrame, List[Polygon]],
    angle_tolerance: float = 10,
    simplify_tolerance: float = 0.5,
    orthogonalize: bool = True,
    preserve_topology: bool = True,
) -> Union[gpd.GeoDataFrame, List[Polygon]]:
    """
    Regularizes building footprint polygons with multiple techniques beyond minimum
    rotated rectangles.

    Args:
        building_polygons: GeoDataFrame or list of shapely Polygons containing building footprints
        angle_tolerance: Degrees within which angles will be regularized to 90/180 degrees
        simplify_tolerance: Distance tolerance for Douglas-Peucker simplification
        orthogonalize: Whether to enforce orthogonal angles in the final polygons
        preserve_topology: Whether to preserve topology during simplification

    Returns:
        GeoDataFrame or list of shapely Polygons with regularized building footprints
    """
    from shapely import wkt
    from shapely.affinity import rotate
    from shapely.geometry import Polygon

    regularized_buildings = []
    kept_indices = []

    # Check if we're dealing with a GeoDataFrame
    is_gdf = isinstance(building_polygons, gpd.GeoDataFrame)
    if is_gdf:
        geom_objects = building_polygons.geometry
    else:
        geom_objects = building_polygons

    for row_idx, building in enumerate(geom_objects):
        # Handle potential string representations of geometries
        if isinstance(building, str):
            try:
                # Try to parse as WKT
                building = wkt.loads(building)
            except (ValueError, TypeError):
                logger.warning("Failed to parse geometry string: %s...", building[:30])
                continue

        # Ensure we have a valid geometry
        if not hasattr(building, "simplify"):
            logger.warning("Invalid geometry type: %s", type(building))
            continue

        if building.is_empty or building.area <= 0:
            regularized_buildings.append(building)
            kept_indices.append(row_idx)
            continue

        # Step 1: Simplify to remove noise and small vertices
        simplified = building.simplify(
            simplify_tolerance, preserve_topology=preserve_topology
        )

        if orthogonalize:
            # Make sure we have a valid polygon with an exterior
            if (
                not hasattr(simplified, "exterior")
                or simplified.exterior is None
                or simplified.is_empty
                or simplified.area <= 0
            ):
                logger.warning("Simplified geometry has no exterior: %s", simplified)
                regularized_buildings.append(building)  # Use original instead
                kept_indices.append(row_idx)
                continue

            # Step 2: Get the dominant angle to rotate building
            coords = np.array(simplified.exterior.coords)

            # Make sure we have enough coordinates for angle calculation
            if len(coords) < 3:
                logger.warning(
                    "Not enough coordinates for angle calculation: %d", len(coords)
                )
                regularized_buildings.append(building)  # Use original instead
                kept_indices.append(row_idx)
                continue

            dominant_angle, _, _ = _dominant_angle_histogram(coords)

            # Step 3: Rotate to align with axes, regularize, then rotate back
            # Use the original centroid for both forward and inverse rotations
            # so geometry modifications do not shift the polygon position.
            orig_centroid = building.centroid
            rotated = rotate(simplified, -dominant_angle, origin=orig_centroid)

            # Step 4: Rectify coordinates to enforce right angles
            ext_coords = np.array(rotated.exterior.coords)
            rect_coords = []

            # Regularize each vertex to create orthogonal corners
            for i in range(len(ext_coords) - 1):
                rect_coords.append(ext_coords[i])

                # Check if we need to add a right-angle vertex
                angle = (
                    np.arctan2(
                        ext_coords[(i + 1) % (len(ext_coords) - 1), 1]
                        - ext_coords[i, 1],
                        ext_coords[(i + 1) % (len(ext_coords) - 1), 0]
                        - ext_coords[i, 0],
                    )
                    * 180
                    / np.pi
                )

                if abs(angle % 90) > angle_tolerance and abs(angle % 90) < (
                    90 - angle_tolerance
                ):
                    # Add intermediate point to create right angle
                    rect_coords.append(
                        [
                            ext_coords[(i + 1) % (len(ext_coords) - 1), 0],
                            ext_coords[i, 1],
                        ]
                    )

            # Close the polygon by adding the first point again
            rect_coords.append(rect_coords[0])

            # Create regularized polygon and rotate back around orig_centroid
            regularized = Polygon(rect_coords)
            final_building = rotate(regularized, dominant_angle, origin=orig_centroid)
        else:
            final_building = simplified

        regularized_buildings.append(final_building)
        kept_indices.append(row_idx)

    # If input was a GeoDataFrame, preserve attribute columns, index, and CRS
    if is_gdf:
        geom_col = building_polygons.geometry.name
        result_gdf = building_polygons.iloc[kept_indices].copy()
        result_gdf[geom_col] = regularized_buildings
        result_gdf = result_gdf.set_geometry(geom_col)
        return result_gdf
    else:
        return regularized_buildings


def hybrid_regularization(
    building_polygons: Union[gpd.GeoDataFrame, List[Polygon]],
) -> Union[gpd.GeoDataFrame, List[Polygon]]:
    """
    A comprehensive hybrid approach to building footprint regularization.

    Applies different strategies based on building characteristics.

    Args:
        building_polygons: GeoDataFrame or list of shapely Polygons containing building footprints

    Returns:
        GeoDataFrame or list of shapely Polygons with regularized building footprints
    """
    from shapely.affinity import rotate
    from shapely.geometry import Polygon

    # Use minimum_rotated_rectangle instead of oriented_envelope
    try:
        from shapely.minimum_rotated_rectangle import minimum_rotated_rectangle
    except ImportError:
        # For older Shapely versions
        def minimum_rotated_rectangle(geom):
            """Calculate the minimum rotated rectangle for a geometry"""
            # For older Shapely versions, implement a simple version
            return geom.minimum_rotated_rectangle

    # Determine input type for correct return
    is_gdf = isinstance(building_polygons, gpd.GeoDataFrame)

    # Extract geometries if GeoDataFrame
    if is_gdf:
        geom_objects = building_polygons.geometry
    else:
        geom_objects = building_polygons

    results = []

    for building in geom_objects:
        # 1. Analyze building characteristics
        if not hasattr(building, "exterior") or building.is_empty or building.area <= 0:
            results.append(building)
            continue

        # Calculate shape complexity metrics
        complexity = building.length / (4 * np.sqrt(building.area))

        # Calculate dominant angle via length-weighted 1-degree histogram over [0, 90)
        coords = np.array(building.exterior.coords)
        dominant_angle, _, _ = _dominant_angle_histogram(coords)

        # Check if building is close to orthogonal
        is_orthogonal = min(dominant_angle % 45, 45 - (dominant_angle % 45)) < 5
        orig_centroid = building.centroid

        # 2. Apply appropriate regularization strategy
        if complexity > 1.5:
            # Complex buildings: use minimum rotated rectangle
            result = minimum_rotated_rectangle(building)
        elif is_orthogonal:
            # Near-orthogonal buildings: orthogonalize in place
            rotated = rotate(building, -dominant_angle, origin=orig_centroid)

            # Create orthogonal hull in rotated space
            bounds = rotated.bounds
            ortho_hull = Polygon(
                [
                    (bounds[0], bounds[1]),
                    (bounds[2], bounds[1]),
                    (bounds[2], bounds[3]),
                    (bounds[0], bounds[3]),
                ]
            )

            result = rotate(ortho_hull, dominant_angle, origin=orig_centroid)
        else:
            # Diagonal buildings: use custom approach for diagonal buildings
            # Rotate to align with axes
            rotated = rotate(building, -dominant_angle, origin=orig_centroid)

            # Simplify in rotated space
            simplified = rotated.simplify(0.3, preserve_topology=True)

            # Get the bounds in rotated space
            bounds = simplified.bounds
            min_x, min_y, max_x, max_y = bounds

            # Create a rectangular hull in rotated space
            rect_poly = Polygon(
                [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]
            )

            # Rotate back to original orientation around orig_centroid
            result = rotate(rect_poly, dominant_angle, origin=orig_centroid)

        results.append(result)

    # Return in same format as input, preserving original attribute columns
    if is_gdf:
        geom_col = building_polygons.geometry.name
        result_gdf = building_polygons.copy()
        result_gdf[geom_col] = results
        result_gdf = result_gdf.set_geometry(geom_col)
        return result_gdf
    else:
        return results


def adaptive_regularization(
    building_polygons: Union[gpd.GeoDataFrame, List[Polygon]],
    simplify_tolerance: float = 0.5,
    area_threshold: float = 0.9,
    preserve_shape: bool = True,
) -> Union[gpd.GeoDataFrame, List[Polygon]]:
    """
    Adaptively regularizes building footprints based on their characteristics.

    This approach determines the best regularization method for each building.

    Args:
        building_polygons: GeoDataFrame or list of shapely Polygons
        simplify_tolerance: Distance tolerance for simplification
        area_threshold: Minimum acceptable area ratio
        preserve_shape: Whether to preserve overall shape for complex buildings

    Returns:
        GeoDataFrame or list of shapely Polygons with regularized building footprints
    """
    from shapely.affinity import rotate
    from shapely.geometry import Polygon

    # Analyze the overall dataset to set appropriate parameters
    if is_gdf := isinstance(building_polygons, gpd.GeoDataFrame):
        geom_objects = building_polygons.geometry
    else:
        geom_objects = building_polygons

    results = []

    for building in geom_objects:
        # Skip invalid or degenerate geometries
        if not hasattr(building, "exterior") or building.is_empty or building.area <= 0:
            results.append(building)
            continue

        # Measure building complexity
        complexity = building.length / (4 * np.sqrt(building.area))

        # Determine dominant angle via length-weighted 1-degree histogram over [0, 90)
        coords = np.array(building.exterior.coords)
        dominant_angle, hist, total_length = _dominant_angle_histogram(coords)

        # Calculate direction clarity using a +-2 degree circular window around peak
        if total_length > 0:
            peak_bin = int(dominant_angle) % 90
            window_bins = [(peak_bin + offset) % 90 for offset in (-2, -1, 0, 1, 2)]
            direction_clarity = float(hist[window_bins].sum() / total_length)
        else:
            direction_clarity = 0.0

        # Choose regularization method based on building characteristics
        if complexity < 1.2 and direction_clarity > 0.5:
            orig_centroid = building.centroid

            # Rotate to align with coordinate system
            rotated = rotate(building, -dominant_angle, origin=orig_centroid)

            # Create bounding box in rotated space
            bounds = rotated.bounds
            rect = Polygon(
                [
                    (bounds[0], bounds[1]),
                    (bounds[2], bounds[1]),
                    (bounds[2], bounds[3]),
                    (bounds[0], bounds[3]),
                ]
            )

            # Rotate back around orig_centroid
            result = rotate(rect, dominant_angle, origin=orig_centroid)

            # Quality check
            if (
                result.area / building.area < area_threshold
                or result.area / building.area > (1.0 / area_threshold)
            ):
                # Too much area change, use simplified original
                result = building.simplify(simplify_tolerance, preserve_topology=True)

        else:
            # Complex building or no clear direction: preserve shape
            if preserve_shape:
                # Simplify with topology preservation
                result = building.simplify(simplify_tolerance, preserve_topology=True)
            else:
                # Fall back to convex hull for very complex shapes
                result = building.convex_hull

        results.append(result)

    # Return in same format as input, preserving original attribute columns
    if is_gdf:
        geom_col = building_polygons.geometry.name
        result_gdf = building_polygons.copy()
        result_gdf[geom_col] = results
        result_gdf = result_gdf.set_geometry(geom_col)
        return result_gdf
    else:
        return results


def _drop_leading_unit_dims(da: xr.DataArray) -> xr.DataArray:
    """Drop leading length-1 dimensions (e.g. a single band) while keeping at least 2 axes."""
    while da.ndim > 2 and da.shape[0] == 1:
        da = da.isel({da.dims[0]: 0}, drop=True)
    return da


def region_groups(
    image: Union[str, "xr.DataArray", np.ndarray],
    connectivity: int = 1,
    min_size: int = 10,
    max_size: Optional[int] = None,
    threshold: Optional[int] = None,
    properties: Optional[List[str]] = None,
    intensity_image: Optional[Union[str, "xr.DataArray", np.ndarray]] = None,
    out_csv: Optional[str] = None,
    out_vector: Optional[str] = None,
    out_image: Optional[str] = None,
    **kwargs: Any,
) -> Union[Tuple[np.ndarray, "pd.DataFrame"], Tuple["xr.DataArray", "pd.DataFrame"]]:
    """
    Segment regions in an image and filter them based on size.

    Args:
        image (Union[str, xr.DataArray, np.ndarray]): Input image, can be a file
            path, xarray DataArray, or numpy array. Nodata pixels of a file or
            DataArray are background. Like other background, small nodata areas
            enclosed by a region are filled (see ``threshold``).
        connectivity (int, optional): Connectivity for labeling. Defaults to 1
            for 4-connectivity. Use 2 for 8-connectivity.
        min_size (int, optional): Minimum size of regions to keep. Defaults to 10.
        max_size (Optional[int], optional): Maximum size of regions to keep.
            Defaults to None.
        threshold (Optional[int], optional): Threshold for filling enclosed
            holes (in spacing units when ``spacing`` is passed, otherwise
            pixels). Background components touching the image border are not
            filled. Defaults to None, which is equal to min_size.
        properties (Optional[List[str]], optional): List of properties to measure.
            See https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops
            Defaults to None.
        intensity_image (Optional[Union[str, xr.DataArray, np.ndarray]], optional):
            Intensity image to measure properties. Defaults to None.
        out_csv (Optional[str], optional): Path to save the properties as a CSV file.
            Defaults to None.
        out_vector (Optional[str], optional): Path to save the vector file.
            Defaults to None.
        out_image (Optional[str], optional): Path to save the output image.
            Defaults to None.

    Returns:
        Union[Tuple[np.ndarray, pd.DataFrame], Tuple[xr.DataArray, pd.DataFrame]]: Labeled image and properties DataFrame.
    """
    import scipy.ndimage as ndi
    from skimage import measure

    # Import raster_to_vector lazily to avoid circular imports
    from geoai.utils import raster_to_vector

    if isinstance(image, str):
        ds = rxr.open_rasterio(image)
        da = _drop_leading_unit_dims(ds.sel(band=1))
        array = da.values
    elif isinstance(image, xr.DataArray):
        # Drop a length-1 band dimension so labels fit back into ``da``,
        # but keep the spatial axes even when one of them has length 1
        da = _drop_leading_unit_dims(image)
        array = da.values
    elif isinstance(image, np.ndarray):
        array = image
    else:
        raise ValueError(
            "The input image must be a file path, xarray DataArray, or numpy array."
        )

    # Nodata pixels are background, not a region
    nodata = None
    if not isinstance(image, np.ndarray):
        try:
            nodata = da.rio.nodata
        except (OverflowError, ValueError):
            # Reading the value fails if it does not fit in the dtype, e.g. for a
            # thresholded raster that keeps the nodata of its source. It does not
            # describe the pixels of the mask then, so it is ignored.
            pass
    if nodata is not None:
        array = array.copy()
        array[np.isnan(array) if np.isnan(nodata) else array == nodata] = 0

    if threshold is None:
        threshold = min_size

    # Define a custom function to calculate median intensity
    def intensity_median(region, intensity_image):
        # Extract the intensity values for the region
        return np.median(intensity_image[region])

    # Add your custom function to the list of extra properties
    if intensity_image is not None:
        extra_props = (intensity_median,)
    else:
        extra_props = None

    if properties is None:
        properties = [
            "label",
            "area",
            "area_bbox",
            "area_convex",
            "area_filled",
            "axis_major_length",
            "axis_minor_length",
            "eccentricity",
            "equivalent_diameter_area",
            "extent",
            "orientation",
            "perimeter",
            "solidity",
        ]

        if intensity_image is not None:

            properties += [
                "intensity_max",
                "intensity_mean",
                "intensity_min",
                "intensity_std",
            ]

    if intensity_image is not None:
        if isinstance(intensity_image, str):
            ds = rxr.open_rasterio(intensity_image)
            intensity_da = _drop_leading_unit_dims(ds.sel(band=1))
            intensity_image = intensity_da.values
        elif isinstance(intensity_image, xr.DataArray):
            intensity_image = _drop_leading_unit_dims(intensity_image).values
        elif isinstance(intensity_image, np.ndarray):
            pass
        else:
            raise ValueError(
                "The intensity_image must be a file path, xarray DataArray, or numpy array."
            )

    label_image = measure.label(array, connectivity=connectivity)

    # Sizes (regions and holes) are measured in spacing units when given
    spacing = kwargs.get("spacing")
    pixel_area = 1.0
    if spacing is not None:
        spacing_arr = np.broadcast_to(
            np.asarray(spacing, dtype=float), (label_image.ndim,)
        )
        pixel_area = float(np.prod(spacing_arr))

    # Filter regions by size using a vectorized boolean lookup table
    unique_labels, counts = np.unique(label_image, return_counts=True)
    if unique_labels.size > 0:
        if spacing is not None:
            sizes = counts.astype(float) * pixel_area
        else:
            sizes = counts
        keep_lut = np.zeros(int(unique_labels.max()) + 1, dtype=bool)
        keep_mask = (unique_labels != 0) & (sizes >= min_size)
        if max_size is not None:
            keep_mask &= sizes <= max_size
        keep_lut[unique_labels[keep_mask]] = True
        label_image = np.where(keep_lut[label_image], label_image, 0)

    # Find the background (holes) which are zeros
    holes = label_image == 0

    # Label the holes (connected components in the background)
    labeled_holes, _ = ndi.label(holes)

    # Measure properties of the labeled holes, including area and bounding box
    hole_props = measure.regionprops(labeled_holes)

    # Loop through each hole and fill it if it is smaller than the threshold.
    # Background that touches the image edge is not enclosed, so not a hole.
    ndim = label_image.ndim
    for prop in hole_props:
        bbox = prop.bbox
        if any(
            bbox[i] == 0 or bbox[i + ndim] == label_image.shape[i] for i in range(ndim)
        ):
            continue
        if prop.area * pixel_area < threshold:
            # Get the coordinates of the small hole
            coords = prop.coords

            # Find the surrounding region's ID (non-zero value near the hole)
            surrounding_region_values = []
            for coord in coords:
                # Get a 3^N neighborhood around the hole pixel/voxel
                slices = tuple(slice(max(0, int(c) - 1), int(c) + 2) for c in coord)
                neighbors = label_image[slices]
                # Exclude the hole pixels (zeros) and get region values
                region_values = neighbors[neighbors != 0]
                if region_values.size > 0:
                    surrounding_region_values.append(
                        region_values[0]
                    )  # Take the first non-zero value

            if surrounding_region_values:
                # Fill the hole with the mode (most frequent) of the surrounding region values
                fill_value = max(
                    set(surrounding_region_values), key=surrounding_region_values.count
                )
                label_image[tuple(coords.T)] = fill_value

    label_image, num_labels = measure.label(
        label_image, connectivity=connectivity, return_num=True
    )
    props = measure.regionprops_table(
        label_image,
        properties=properties,
        intensity_image=intensity_image,
        extra_properties=extra_props,
        **kwargs,
    )

    df = pd.DataFrame(props)
    if "axis_major_length" in df.columns and "axis_minor_length" in df.columns:
        minor = df["axis_minor_length"].to_numpy(dtype=float)
        major = df["axis_major_length"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            df["elongation"] = np.where(minor > 0, major / minor, np.nan)

    dtype = "uint8"
    if num_labels > 255 and num_labels <= 65535:
        dtype = "uint16"
    elif num_labels > 65535:
        dtype = "uint32"

    if out_csv is not None:
        df.to_csv(out_csv, index=False)

    if isinstance(image, np.ndarray):
        return label_image, df
    else:
        da = da.copy()
        # Labels use 0 as background. Any other nodata value of the input may not
        # fit in their dtype or may be the label of a region. An input opened with
        # masked=True reports NaN and keeps the value of the file as encoded nodata.
        # That value is read as is, because it may not fit in the dtype either.
        keep_zero = nodata == 0 or da.encoding.get("_FillValue") == 0
        da = da.rio.write_nodata(None, encoded=True).rio.write_nodata(None)
        # rioxarray falls back to these attributes if there is no _FillValue
        for name in ("missing_value", "fill_value", "nodata"):
            da.attrs.pop(name, None)
        if keep_zero:
            da = da.rio.write_nodata(0)
        da.values = label_image
        if out_image is not None:
            da.rio.to_raster(out_image, dtype=dtype)

        if out_vector is not None:
            tmp_raster = None
            tmp_vector = None
            try:
                if out_image is None:
                    tmp_raster = temp_file_path(".tif")
                    da.rio.to_raster(tmp_raster, dtype=dtype)
                    tmp_vector = temp_file_path(".gpkg")
                    raster_to_vector(
                        tmp_raster,
                        tmp_vector,
                        attribute_name="value",
                        unique_attribute_value=False,
                    )
                else:
                    tmp_vector = temp_file_path(".gpkg")
                    raster_to_vector(
                        out_image,
                        tmp_vector,
                        attribute_name="value",
                        unique_attribute_value=False,
                    )
                gdf = gpd.read_file(tmp_vector)
                if "value" not in gdf.columns:
                    # raster_to_vector writes no attributes if there are no polygons
                    gdf["value"] = pd.Series(dtype=int)
                gdf["label"] = gdf["value"].astype(int)
                gdf.drop(columns=["value"], inplace=True)
                gdf2 = pd.merge(gdf, df, on="label", how="left")
                gdf2.to_file(out_vector)
                gdf2.sort_values("label", inplace=True)
                df = gdf2
            finally:
                try:
                    if tmp_raster is not None and os.path.exists(tmp_raster):
                        os.remove(tmp_raster)
                    if tmp_vector is not None and os.path.exists(tmp_vector):
                        os.remove(tmp_vector)
                except OSError as e:
                    logger.warning("Failed to delete temporary files: %s", str(e))

        return da, df


def regularize(
    data: Union[gpd.GeoDataFrame, str],
    parallel_threshold: float = 1.0,
    target_crs: Optional[Union[str, "pyproj.CRS"]] = None,
    simplify: bool = True,
    simplify_tolerance: float = 0.5,
    allow_45_degree: bool = True,
    diagonal_threshold_reduction: float = 15,
    allow_circles: bool = True,
    circle_threshold: float = 0.9,
    num_cores: int = 1,
    include_metadata: bool = False,
    output_path: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Regularizes polygon geometries in a GeoDataFrame by aligning edges.

    Aligns edges to be parallel or perpendicular (optionally also 45 degrees)
    to their main direction. Handles reprojection, initial simplification,
    regularization, geometry cleanup, and parallel processing.

    This function is a wrapper around the `regularize_geodataframe` function
    from the `buildingregulariser` package. Credits to the original author
    Nick Wright. Check out the repo at https://github.com/DPIRD-DMA/Building-Regulariser.

    Args:
        data (Union[gpd.GeoDataFrame, str]): Input GeoDataFrame with polygon or multipolygon geometries,
            or a file path to the GeoDataFrame.
        parallel_threshold (float, optional): Distance threshold for merging nearly parallel adjacent edges
            during regularization. Defaults to 1.0.
        target_crs (Optional[Union[str, "pyproj.CRS"]], optional): Target Coordinate Reference System for
            processing. If None, uses the input GeoDataFrame's CRS. Processing is more reliable in a
            projected CRS. Defaults to None.
        simplify (bool, optional): If True, applies initial simplification to the geometry before
            regularization. Defaults to True.
        simplify_tolerance (float, optional): Tolerance for the initial simplification step (if `simplify`
            is True). Also used for geometry cleanup steps. Defaults to 0.5.
        allow_45_degree (bool, optional): If True, allows edges to be oriented at 45-degree angles relative
            to the main direction during regularization. Defaults to True.
        diagonal_threshold_reduction (float, optional): Reduction factor in degrees to reduce the likelihood
            of diagonal edges being created. Larger values reduce the likelihood of diagonal edges.
            Defaults to 15.
        allow_circles (bool, optional): If True, attempts to detect polygons that are nearly circular and
            replaces them with perfect circles. Defaults to True.
        circle_threshold (float, optional): Intersection over Union (IoU) threshold used for circle detection
            (if `allow_circles` is True). Value between 0 and 1. Defaults to 0.9.
        num_cores (int, optional): Number of CPU cores to use for parallel processing. If 1, processing is
            done sequentially. Defaults to 1.
        include_metadata (bool, optional): If True, includes metadata about the regularization process in the
            output GeoDataFrame. Defaults to False.
        output_path (Optional[str], optional): Path to save the output GeoDataFrame. If None, the output is
            not saved. Defaults to None.
        **kwargs: Additional keyword arguments to pass to the `to_file` method when saving the output.

    Returns:
        gpd.GeoDataFrame: A new GeoDataFrame with regularized polygon geometries. Original attributes are
        preserved. Geometries that failed processing might be dropped.

    Raises:
        ValueError: If the input data is not a GeoDataFrame or a file path, or if the input GeoDataFrame is empty.
    """
    try:
        from buildingregulariser import regularize_geodataframe
    except ImportError as exc:
        raise ImportError(
            "The 'buildingregulariser' package is required for regularize(). "
            "Install it with: pip install buildingregulariser"
        ) from exc

    if isinstance(data, str):
        data = gpd.read_file(data)
    elif not isinstance(data, gpd.GeoDataFrame):
        raise ValueError("Input data must be a GeoDataFrame or a file path.")

    # Check if the input data is empty
    if data.empty:
        raise ValueError("Input GeoDataFrame is empty.")

    gdf = regularize_geodataframe(
        data,
        parallel_threshold=parallel_threshold,
        target_crs=target_crs,
        simplify=simplify,
        simplify_tolerance=simplify_tolerance,
        allow_45_degree=allow_45_degree,
        diagonal_threshold_reduction=diagonal_threshold_reduction,
        allow_circles=allow_circles,
        circle_threshold=circle_threshold,
        num_cores=num_cores,
        include_metadata=include_metadata,
    )

    if output_path:
        gdf.to_file(output_path, **kwargs)

    return gdf
