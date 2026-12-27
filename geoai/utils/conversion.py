"""Data conversion and coordinate transformation utilities."""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

import geopandas as gpd
import leafmap
import numpy as np
import rasterio

# Importing rioxarray registers the .rio accessor used below.
import rioxarray  # noqa: F401
import xarray as xr

__all__ = [
    "dict_to_rioxarray",
    "dict_to_image",
    "coords_to_xy",
    "rowcol_to_xy",
    "bbox_to_xy",
]


def dict_to_rioxarray(data_dict: Dict) -> xr.DataArray:
    """Convert a dictionary to a xarray DataArray. The dictionary should contain the
    following keys: "crs", "bounds", and "image". It can be generated from a TorchGeo
    dataset sampler.

    Args:
        data_dict (Dict): The dictionary containing the data. The ``image`` value must
            have shape ``(H, W)``, ``(C, H, W)``, or ``(T, C, H, W)``.

    Returns:
        xr.DataArray: The xarray DataArray.

    Raises:
        ValueError: If the image does not have 2, 3, or 4 dimensions.
    """

    from collections import namedtuple

    from affine import Affine

    BoundingBox = namedtuple("BoundingBox", ["minx", "maxx", "miny", "maxy"])

    # Extract components from the dictionary
    crs = data_dict["crs"]
    bounds = data_dict["bounds"]
    image_tensor = data_dict["image"]

    if hasattr(bounds, "left"):
        bounds = BoundingBox(bounds.left, bounds.right, bounds.bottom, bounds.top)

    # Convert tensor to numpy array if needed
    if hasattr(image_tensor, "detach"):
        image_array = image_tensor.detach().cpu().numpy()
    elif hasattr(image_tensor, "numpy"):
        # For PyTorch tensors or tensor-like objects
        image_array = image_tensor.numpy()
    else:
        # If it's already a numpy array or similar
        image_array = np.array(image_tensor)

    if image_array.ndim == 2:
        image_array = image_array[np.newaxis, ...]
    elif image_array.ndim not in (3, 4):
        raise ValueError(
            "image must have one of the accepted shapes: (H, W), (C, H, W), "
            f"or (T, C, H, W); got shape {image_array.shape}"
        )

    # Calculate pixel resolution (supports both 3D (C, H, W) and 4D (T, C, H, W))
    width = image_array.shape[-1]
    height = image_array.shape[-2]

    res_x = (bounds.maxx - bounds.minx) / width
    res_y = (bounds.maxy - bounds.miny) / height

    # Create the transform matrix
    transform = Affine(res_x, 0.0, bounds.minx, 0.0, -res_y, bounds.maxy)

    # Create dimensions
    x_coords = np.linspace(bounds.minx + res_x / 2, bounds.maxx - res_x / 2, width)
    y_coords = np.linspace(bounds.maxy - res_y / 2, bounds.miny + res_y / 2, height)

    # If time dimension exists in the bounds and array is 4D (time, band, y, x)
    if image_array.ndim == 4:
        if hasattr(bounds, "mint") and hasattr(bounds, "maxt"):
            t_coords = (
                [bounds.mint]
                if image_array.shape[0] == 1
                else np.linspace(bounds.mint, bounds.maxt, image_array.shape[0])
            )
        else:
            t_coords = np.arange(image_array.shape[0])
        da = xr.DataArray(
            image_array,
            dims=("time", "band", "y", "x"),
            coords={
                "time": t_coords,
                "band": np.arange(1, image_array.shape[1] + 1),
                "y": y_coords,
                "x": x_coords,
            },
        )
    else:
        # Multi-band single time (band, y, x)
        da = xr.DataArray(
            image_array,
            dims=("band", "y", "x"),
            coords={
                "band": np.arange(1, image_array.shape[0] + 1),
                "y": y_coords,
                "x": x_coords,
            },
        )

    # Set spatial attributes
    da.rio.write_crs(crs, inplace=True)
    da.rio.write_transform(transform, inplace=True)

    return da


def dict_to_image(
    data_dict: Dict[str, Any], output: Optional[str] = None, **kwargs: Any
) -> Union[str, Any]:
    """Convert a dictionary containing spatial data to a rasterio dataset or save it to
    a file. The dictionary should contain the following keys: "crs", "bounds", and "image".
    It can be generated from a TorchGeo dataset sampler.

    This function transforms a dictionary with CRS, bounding box, and image data
    into a rasterio DatasetReader using leafmap's array_to_image utility after
    first converting to a rioxarray DataArray.

    Args:
        data_dict: A dictionary containing:
            - 'crs': A pyproj CRS object
            - 'bounds': A BoundingBox object with minx, maxx, miny, maxy attributes
              and optionally mint, maxt for temporal bounds
            - 'image': A tensor or array-like object with image data
        output: Optional path to save the image to a file. If not provided, the image
            will be returned as a rasterio DatasetReader object.
        **kwargs: Additional keyword arguments to pass to leafmap.array_to_image.
            Common options include:
            - colormap: str, name of the colormap (e.g., 'viridis', 'terrain')
            - vmin: float, minimum value for colormap scaling
            - vmax: float, maximum value for colormap scaling

    Returns:
        A rasterio DatasetReader object that can be used for visualization or
        further processing.

    Examples:
        >>> image = dict_to_image(
        ...     {'crs': CRS.from_epsg(26911), 'bounds': bbox, 'image': tensor},
        ...     colormap='terrain'
        ... )
        >>> fig, ax = plt.subplots(figsize=(10, 10))
        >>> show(image, ax=ax)
    """
    da = dict_to_rioxarray(data_dict)

    if output is not None:
        out_dir = os.path.abspath(os.path.dirname(output))
        if not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        da.rio.to_raster(output)
        return output
    else:
        image = leafmap.array_to_image(da, **kwargs)
        return image


def coords_to_xy(
    src_fp: str,
    coords: np.ndarray,
    coord_crs: Optional[str] = "epsg:4326",
    return_out_of_bounds: bool = False,
    **kwargs: Any,
) -> Union[np.ndarray, Tuple[np.ndarray, List[int]]]:
    """Converts a list or array of coordinates to pixel coordinates, i.e., (col, row) coordinates.

    Args:
        src_fp: The source raster file path.
        coords: A 2D or 3D array of coordinates. Can be of shape [[x1, y1], [x2, y2], ...]
                or [[[x1, y1]], [[x2, y2]], ...].
        coord_crs: The coordinate CRS of the input coordinates. Reprojection is
            skipped when ``None``, matching the raster CRS, or when the raster
            has no CRS. Defaults to "epsg:4326".
        return_out_of_bounds: Whether to return out-of-bounds coordinates. Defaults to False.
        **kwargs: Additional keyword arguments to pass to rasterio.transform.rowcol.

    Returns:
        Pixel coordinates with out-of-bounds points removed. For 3D input with
        one point per group, the result keeps its 3D layout. When a group can
        contain multiple points and any point is removed, the result is flat.
        If requested, also returns the indices of removed points in flattened order.
    """
    if isinstance(coords, np.ndarray):
        if coords.ndim not in (2, 3) or coords.shape[-1] != 2:
            raise ValueError("coords must have shape (n, 2) or (n, m, 2).")
        if coords.size == 0:
            output = np.empty(coords.shape, dtype=int)
            return (output, []) if return_out_of_bounds else output
    elif len(coords) == 0:
        output = np.empty((0, 2), dtype=int)
        return (output, []) if return_out_of_bounds else output

    from rasterio.warp import transform as transform_coords

    out_of_bounds = []
    if isinstance(coords, np.ndarray):
        input_is_3d = coords.ndim == 3  # Check if the input is a 3D array
    else:
        input_is_3d = False

    # Flatten the 3D array to 2D if necessary
    if input_is_3d:
        original_shape = coords.shape  # Store the original shape
        coords = coords.reshape(-1, 2)  # Flatten to 2D

    # Convert ndarray to a list if necessary
    if isinstance(coords, np.ndarray):
        coords = coords.tolist()

    xs, ys = zip(*coords)
    with rasterio.open(src_fp) as src:
        width = src.width
        height = src.height
        if coord_crs is not None and src.crs is not None and coord_crs != src.crs:
            xs, ys = transform_coords(coord_crs, src.crs, xs, ys)
        rows, cols = rasterio.transform.rowcol(src.transform, xs, ys, **kwargs)

    result = [[col, row] for col, row in zip(cols, rows)]

    output = []

    for i, (x, y) in enumerate(result):
        if x >= 0 and y >= 0 and x < width and y < height:
            output.append([x, y])
        else:
            out_of_bounds.append(i)

    output = np.array(output)
    if input_is_3d:
        if not out_of_bounds:
            output = output.reshape(original_shape)
        elif original_shape[1] == 1:
            output = output.reshape(-1, 1, 2)
        else:
            # Removing individual points can break the original group boundaries.
            output = output.reshape(-1, 2)

    # Handle cases where no valid pixel coordinates are found
    if len(output) == 0:
        logger.warning("No valid pixel coordinates found.")
    elif out_of_bounds:
        logger.warning("Some coordinates are out of the image boundary.")

    if return_out_of_bounds:
        return output, out_of_bounds
    else:
        return output


def rowcol_to_xy(
    src_fp: str,
    rows: Optional[List[int]] = None,
    cols: Optional[List[int]] = None,
    boxes: Optional[List[List[int]]] = None,
    zs: Optional[List[float]] = None,
    offset: str = "center",
    output: Optional[str] = None,
    dst_crs: Optional[str] = "EPSG:4326",
    **kwargs: Any,
) -> Optional[List[List[float]]]:
    """Converts a list of (row, col) coordinates to (x, y) coordinates.

    Args:
        src_fp (str): The source raster file path.
        rows (list, optional): A list of row coordinates. Defaults to None.
        cols (list, optional): A list of col coordinates. Defaults to None.
        boxes (list, optional): A list of (row, col) coordinates in the format of [[left, top, right, bottom], [left, top, right, bottom], ...]
        zs: zs (list or float, optional): Height associated with coordinates. Primarily used for RPC based coordinate transformations.
        offset (str, optional): Determines if the returned coordinates are for the center of the pixel or for a corner.
        output (str, optional): The output vector file path. Defaults to None.
        dst_crs (str, optional): The CRS for returned points and boxes. Defaults to
            "EPSG:4326".
        **kwargs: Additional keyword arguments to pass to rasterio.transform.xy.

    Returns:
        Points or box envelopes in dst_crs. Boxes are computed from all four
        corners (using offset) as [minx, miny, maxx, maxy] (reprojected boxes
        follow rasterio.warp.transform_bounds, which returns
        (west, south, east, north) when crossing the antimeridian). Coordinates
        stay in the raster CRS when dst_crs is None, it matches dst_crs, or the
        raster has no CRS.
    """

    if boxes is not None:
        rows = []
        cols = []

        for box in boxes:
            left, top, right, bottom = box
            rows.extend([top, top, bottom, bottom])
            cols.extend([left, right, right, left])

    if rows is None or cols is None:
        raise ValueError("rows and cols must be provided.")

    with rasterio.open(src_fp) as src:
        xy_zs = None if boxes is not None else zs
        xs, ys = rasterio.transform.xy(
            src.transform, rows, cols, xy_zs, offset, **kwargs
        )
        src_crs = src.crs

    if boxes is None:
        if dst_crs is not None and src_crs is not None and src_crs != dst_crs:
            from rasterio.warp import transform as transform_coords

            xs, ys = transform_coords(src_crs, dst_crs, xs, ys)
        return [[x, y] for x, y in zip(xs, ys)]
    else:
        result = [
            [
                float(min(xs[i : i + 4])),
                float(min(ys[i : i + 4])),
                float(max(xs[i : i + 4])),
                float(max(ys[i : i + 4])),
            ]
            for i in range(0, len(xs), 4)
        ]

        if output is not None:
            from .vector import boxes_to_vector

            output_crs = dst_crs if dst_crs is not None else src_crs
            boxes_to_vector(result, src_crs, output_crs, output)
        else:
            if dst_crs is not None and src_crs is not None and src_crs != dst_crs:
                from rasterio.warp import transform_bounds

                result = [
                    list(transform_bounds(src_crs, dst_crs, *bounds))
                    for bounds in result
                ]
            return result


def bbox_to_xy(
    src_fp: str, coords: List[float], coord_crs: str = "epsg:4326", **kwargs: Any
) -> Optional[Union[List[float], List[List[float]]]]:
    """Converts map bounds to pixel boxes in (col, row) coordinates.

    All four box corners are transformed into pixel space with
    ``rasterio.transform.rowcol`` (using ``**kwargs``, default ``math.floor``)
    so rotated, south-up, and reprojected rasters produce an ordered
    ``[left, top, right, bottom]`` box. Edges within 1e-6 pixels of the
    corresponding raster boundary snap to that boundary to account for
    floating-point error during reprojection.

    Args:
        src_fp (str): The source raster file path.
        coords (list): A list of coordinates in the format of [[minx, miny, maxx, maxy], [minx, miny, maxx, maxy], ...]
        coord_crs (str, optional): The coordinate CRS of the input coordinates. Defaults to "epsg:4326".

    Returns:
        A single [left, top, right, bottom] box, a list of boxes, or None
        if no boxes are within the raster.
    """

    if isinstance(coords, str):
        gdf = gpd.read_file(coords)
        coords = gdf.geometry.bounds.values.tolist()
        if gdf.crs is not None:
            coord_crs = gdf.crs
    elif isinstance(coords, np.ndarray):
        coords = coords.tolist()
    if isinstance(coords, dict):
        import io
        import json

        geojson = json.dumps(coords)
        gdf = gpd.read_file(io.StringIO(geojson), driver="GeoJSON")
        coords = gdf.geometry.bounds.values.tolist()

    elif not isinstance(coords, list):
        raise ValueError("coords must be a list of coordinates.")

    if not coords:
        return None

    if not isinstance(coords[0], list):
        coords = [coords]

    result = []
    edge_tol = 1e-6  # pixels

    with rasterio.open(src_fp) as src:
        width = src.width
        height = src.height

        for coord in coords:
            if not np.all(np.isfinite(coord)):
                continue
            minx, miny, maxx, maxy = coord
            xs = [minx, minx, maxx, maxx]
            ys = [miny, maxy, miny, maxy]

            if coord_crs is not None and src.crs is not None and coord_crs != src.crs:
                from rasterio.warp import transform as transform_coords

                xs, ys = transform_coords(coord_crs, src.crs, xs, ys)

            # Check unrounded edges across all four corners so rotation,
            # south-up transforms, or a custom op cannot hide an overhang.
            rows_f, cols_f = rasterio.transform.rowcol(src.transform, xs, ys, op=float)
            if not (np.all(np.isfinite(rows_f)) and np.all(np.isfinite(cols_f))):
                continue
            left_col = float(min(cols_f))
            right_col = float(max(cols_f))
            top_row = float(min(rows_f))
            bottom_row = float(max(rows_f))
            if not (
                left_col >= -edge_tol
                and top_row >= -edge_tol
                and right_col <= width + edge_tol
                and bottom_row <= height + edge_tol
            ):
                continue

            rows, cols = rasterio.transform.rowcol(src.transform, xs, ys, **kwargs)
            left = min(cols)
            right = max(cols)
            top = min(rows)
            bottom = max(rows)

            # A tiny reprojection error can floor zero to -1 or width to width - 1.
            if abs(left_col) <= edge_tol:
                left = 0
            if abs(top_row) <= edge_tol:
                top = 0
            if abs(right_col - width) <= edge_tol:
                right = width
            if abs(bottom_row - height) <= edge_tol:
                bottom = height

            if (
                0 <= left < width
                and 0 <= top < height
                and 0 <= right <= width
                and 0 <= bottom <= height
            ):
                result.append([left, top, right, bottom])

    if len(result) == 0:
        logger.warning("No valid pixel coordinates found.")
        return None
    elif len(result) == 1:
        return result[0]
    elif len(result) < len(coords):
        logger.warning("Some coordinates are out of the image boundary.")

    return result
