"""This module provides functions to download data, including NAIP imagery and building data from Overture Maps."""

import contextlib
import datetime
import json
import logging
import os
import stat
import subprocess
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import unquote, urlparse

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import planetary_computer as pc
except ImportError:
    pc = None  # type: ignore[assignment]

import pystac
import requests
import rioxarray as rxr
import xarray as xr
from pystac_client import Client
from requests.adapters import HTTPAdapter
from shapely.geometry import box
from urllib3.util.retry import Retry
from .progress import tqdm

logger = logging.getLogger(__name__)

_ORIG_REQUESTS_GET = requests.get
_HTTP_SESSION: Optional[requests.Session] = None
_HTTP_SESSION_LOCK = threading.Lock()
_DEFAULT_CHUNK_SIZE = 65536


def _get_http_session() -> requests.Session:
    """Return a shared ``requests.Session`` configured with retry adapters."""
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        with _HTTP_SESSION_LOCK:
            if _HTTP_SESSION is None:
                session = requests.Session()
                retry = Retry(
                    total=3,
                    backoff_factor=0.5,
                    status_forcelist=(429, 500, 502, 503, 504),
                    allowed_methods=("GET", "HEAD"),
                )
                adapter = HTTPAdapter(max_retries=retry)
                session.mount("http://", adapter)
                session.mount("https://", adapter)
                _HTTP_SESSION = session
    return _HTTP_SESSION


def download_naip(
    bbox: Tuple[float, float, float, float],
    output_dir: str,
    year: Optional[int] = None,
    max_items: int = 10,
    overwrite: bool = False,
    preview: bool = False,
    **kwargs: Any,
) -> List[str]:
    """Download NAIP imagery from Planetary Computer based on a bounding box.

    This function searches for NAIP (National Agriculture Imagery Program) imagery
    from Microsoft's Planetary Computer that intersects with the specified bounding box.
    It downloads the imagery and saves it as GeoTIFF files.

    Args:
        bbox: Bounding box in the format (min_lon, min_lat, max_lon, max_lat) in WGS84 coordinates.
        output_dir: Directory to save the downloaded imagery.
        year: Specific year of NAIP imagery to download (e.g., 2020). If None, returns imagery from all available years.
        max_items: Maximum number of items to download.
        overwrite: If True, overwrite existing files with the same name.
        preview: If True, display a preview of the downloaded imagery.

    Returns:
        List of downloaded file paths.

    Raises:
        Exception: If there is an error downloading or saving the imagery.
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Create a geometry from the bounding box
    geometry = box(*bbox)

    # Connect to Planetary Computer STAC API
    catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")

    # Build query for NAIP data
    search_params = {
        "collections": ["naip"],
        "intersects": geometry,
        "limit": max_items,
    }

    # Add year filter if specified
    if year:
        search_params["query"] = {"naip:year": {"eq": year}}

    for key, value in kwargs.items():
        search_params[key] = value

    # Search for NAIP imagery
    search_results = catalog.search(**search_params)
    items = list(search_results.items())

    if len(items) > max_items:
        items = items[:max_items]

    if not items:
        logger.warning("No NAIP imagery found for the specified region and parameters.")
        return []

    logger.info("Found %d NAIP items.", len(items))

    # Download and save each item
    downloaded_files = []
    for i, item in enumerate(items):
        # Sign the assets (required for Planetary Computer)
        signed_item = pc.sign(item)

        # Get the RGB asset URL
        rgb_asset = signed_item.assets.get("image")
        if not rgb_asset:
            logger.warning("No RGB asset found for item %d", i + 1)
            continue

        # Use the original filename from the asset
        original_filename = os.path.basename(
            rgb_asset.href.split("?")[0]
        )  # Remove query parameters
        output_path = os.path.join(output_dir, original_filename)
        if not overwrite and os.path.exists(output_path):
            logger.info("Skipping existing file: %s", output_path)
            downloaded_files.append(output_path)
            continue

        logger.info("Downloading item %d/%d: %s", i + 1, len(items), original_filename)

        try:
            # Open and save the data with progress bar
            # For direct file download with progress bar
            if rgb_asset.href.startswith("http"):
                download_with_progress(rgb_asset.href, output_path)
                #
            else:
                # Fallback to direct rioxarray opening (less common case)
                data = rxr.open_rasterio(rgb_asset.href)
                data.rio.to_raster(output_path)

            downloaded_files.append(output_path)
            logger.info("Successfully saved to %s", output_path)

            # Optional: Display a preview (uncomment if needed)
            if preview:
                data = rxr.open_rasterio(output_path)
                preview_raster(data)

        except Exception as e:
            logger.error("Error downloading item %d: %s", i + 1, str(e))

    return downloaded_files


def _validate_url(url: str) -> None:
    """Validate that a URL uses an allowed scheme and has a valid structure.

    Args:
        url: The URL to validate.

    Raises:
        ValueError: If the URL scheme is not http or https, or if the URL
            is missing a network location (host).
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"URL scheme must be 'http' or 'https', got {parsed.scheme!r}")
    if not parsed.netloc:
        raise ValueError(f"URL is missing a host: {url!r}")


def _apply_output_permissions(temp_path: str, output_path: str) -> None:
    """Apply existing destination permissions or umask-default mode to *temp_path*."""
    if os.name == "nt":
        return
    try:
        mode = stat.S_IMODE(os.stat(output_path).st_mode)
    except FileNotFoundError:
        umask = None
        try:
            with open("/proc/self/status", encoding="utf-8") as status_file:
                for line in status_file:
                    if line.startswith("Umask:"):
                        umask = int(line.split(":", 1)[1].strip(), 8)
                        break
        except OSError:
            pass
        if umask is None:
            umask = os.umask(0o022)
            os.umask(umask)
        mode = 0o666 & ~umask
    os.chmod(temp_path, mode)


def _validate_filename_component(value: str, name: str) -> str:
    """Validate a single filename component against path separators and traversal."""
    if (
        not value
        or "\x00" in value
        or "/" in value
        or "\\" in value
        or value in (".", "..")
    ):
        raise ValueError(
            f"Invalid {name} {value!r}: must not contain path separators or '..'."
        )
    return value


def download_with_progress(
    url: str,
    output_path: str,
    max_size: Optional[int] = None,
    timeout: Union[float, Tuple[float, float]] = (30, 300),
    session: Optional[requests.Session] = None,
) -> None:
    """Download a file with a progress bar.

    Args:
        url: URL of the file to download.
        output_path: Path where the file will be saved.
        max_size: Maximum allowed file size in bytes. Enforced against both
            the server-reported Content-Length header and cumulative bytes
            streamed. Defaults to None (no limit).
        timeout: Request timeout in seconds, or a (connect, read) timeout
            tuple passed to ``requests.get``. Defaults to (30, 300).
        session: Optional ``requests.Session`` to reuse for HTTP streaming.
            Defaults to None (uses the module-level shared session with retry
            adapters).

    Raises:
        ValueError: If the URL is invalid or the file exceeds *max_size*.
    """
    _validate_url(url)
    if session is not None:
        response = session.get(url, stream=True, timeout=timeout)
    elif requests.get is _ORIG_REQUESTS_GET:
        response = _get_http_session().get(url, stream=True, timeout=timeout)
    else:
        response = requests.get(url, stream=True, timeout=timeout)
    temp_path = None
    try:
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        if max_size is not None and total_size > max_size:
            raise ValueError(
                f"File size ({total_size} bytes) exceeds the maximum "
                f"allowed size ({max_size} bytes)."
            )

        block_size = _DEFAULT_CHUNK_SIZE  # 64 KiB

        # Write to an exclusively created temporary file in the destination
        # directory and move it into place only once the download completes,
        # so interrupted or concurrent transfers never clobber or leave a
        # truncated file at the final path.
        output_dir = os.path.dirname(os.path.abspath(output_path))
        fd, temp_path = tempfile.mkstemp(
            dir=output_dir,
            prefix=".geoai_dl_",
            suffix=".part",
        )
        bytes_written = 0
        with (
            os.fdopen(fd, "wb") as file,
            tqdm(
                desc=os.path.basename(output_path),
                total=total_size,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar,
        ):
            for data in response.iter_content(block_size):
                if not data:
                    continue
                if max_size is not None and bytes_written + len(data) > max_size:
                    raise ValueError(
                        f"Downloaded data exceeds the maximum allowed size "
                        f"({max_size} bytes)."
                    )
                size = file.write(data)
                bytes_written += size
                bar.update(size)

        if (
            total_size > 0
            and not response.headers.get("content-encoding")
            and bytes_written < total_size
        ):
            raise IOError(
                f"Incomplete download: received {bytes_written} of "
                f"{total_size} bytes from {url}."
            )

        _apply_output_permissions(temp_path, output_path)
        os.replace(temp_path, output_path)
    except BaseException:
        if temp_path is not None:
            with contextlib.suppress(OSError):
                os.remove(temp_path)
        raise
    finally:
        response.close()


def preview_raster(data: Any, title: str = None) -> None:
    """Display a preview of the downloaded imagery.

    This function creates a visualization of the downloaded NAIP imagery
    by converting it to an RGB array and displaying it with matplotlib.

    Args:
        data: The raster data as a rioxarray object.
        title: The title for the preview plot.
    """
    # Convert to 8-bit RGB for display
    rgb_data = data.transpose("y", "x", "band").values[:, :, 0:3]
    rgb_data = np.where(rgb_data > 255, 255, rgb_data).astype(np.uint8)

    plt.figure(figsize=(10, 10))
    plt.imshow(rgb_data)
    if title is not None:
        plt.title(title)
    plt.axis("off")
    plt.show()


# Helper function to convert NumPy types to native Python types for JSON serialization
def json_serializable(obj: Any) -> Any:
    """Convert NumPy types to native Python types for JSON serialization.

    Args:
        obj: Any object to convert.

    Returns:
        JSON serializable version of the object.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def get_overture_latest_release(patch=True) -> str:
    """
    Retrieves the value of the 'latest' key from the Overture Maps release JSON file.

    Args:
        patch (bool): If True, returns the full version string (e.g., "2025-02-19.0").

    Returns:
        str: The value of the 'latest' key from the releases.json file.

    Raises:
        requests.RequestException: If there's an issue with the HTTP request.
        KeyError: If the 'latest' key is not found in the JSON data.
        json.JSONDecodeError: If the response cannot be parsed as JSON.
    """
    url = "https://labs.overturemaps.org/data/releases.json"

    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()  # Raise an exception for HTTP errors

        data = response.json()
        if patch:
            latest_release = data.get("latest")
        else:
            latest_release = data.get("latest").split(".")[
                0
            ]  # Extract the version number

        if latest_release is None:
            raise KeyError("The 'latest' key was not found in the releases.json file")

        return latest_release

    except requests.RequestException as e:
        logger.error("Error making the request: %s", e)
        raise
    except json.JSONDecodeError as e:
        logger.error("Error parsing JSON response: %s", e)
        raise
    except KeyError as e:
        logger.error("Key error: %s", e)
        raise


def get_all_overture_types() -> List[str]:
    """Get a list of all available Overture Maps data types.

    Returns:
        list: List of available Overture Maps data types.
    """
    from overturemaps import core

    return core.get_all_overture_types()


def download_overture_buildings(
    bbox: Tuple[float, float, float, float],
    output: str,
    overture_type: str = "building",
    **kwargs: Any,
) -> str:
    """Download building data from Overture Maps for a given bounding box using the overturemaps CLI tool.

    Args:
        bbox: Bounding box in the format (min_lon, min_lat, max_lon, max_lat) in WGS84 coordinates.
        output: Path to save the output file.
        overture_type: The Overture Maps data type to download (building, place, etc.).

    Returns:
        Path to the output file.
    """

    return get_overture_data(
        overture_type=overture_type, bbox=bbox, output=output, **kwargs
    )


def get_overture_data(
    overture_type: str,
    bbox: Tuple[float, float, float, float] = None,
    columns: List[str] = None,
    output: str = None,
    **kwargs: Any,
) -> "gpd.GeoDataFrame":
    """Fetches overture data and returns it as a GeoDataFrame.

    Args:
        overture_type (str): The type of overture data to fetch.It can be one of the following:
            address|building|building_part|division|division_area|division_boundary|place|
            segment|connector|infrastructure|land|land_cover|land_use|water
        bbox (Tuple[float, float, float, float], optional): The bounding box to
            filter the data. Defaults to None.
        columns (List[str], optional): The columns to include in the output.
            Defaults to None.
        output (str, optional): The file path to save the output GeoDataFrame.
            Defaults to None.

    Returns:
        gpd.GeoDataFrame: The fetched overture data as a GeoDataFrame.

    Raises:
        ImportError: If the overture package is not installed.
    """

    try:
        from overturemaps import core
    except ImportError:
        raise ImportError("The overturemaps package is required to use this function")

    gdf = core.geodataframe(overture_type, bbox=bbox)
    if columns is not None:
        gdf = gdf[columns]

    gdf.crs = "EPSG:4326"

    if output is not None:
        out_dir = os.path.dirname(os.path.abspath(output))
        if not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

        if output.lower().endswith((".parquet", ".pq", ".geoparquet")):
            gdf.to_parquet(output, **kwargs)
        else:
            gdf.to_file(output, **kwargs)

    return gdf


def convert_vector_format(
    input_file: str,
    output_format: str = "geojson",
    filter_expression: Optional[str] = None,
) -> str:
    """Convert the downloaded data to a different format or filter it.

    Args:
        input_file: Path to the input file.
        output_format: Format to convert to, one of "geojson", "parquet", "shapefile", "csv".
        filter_expression: Optional GeoDataFrame query expression to filter the data.

    Returns:
        Path to the converted file.
    """
    try:
        # Read the input file
        logger.info(f"Reading {input_file}")
        gdf = gpd.read_file(input_file)

        # Apply filter if specified
        if filter_expression:
            logger.info(f"Filtering data using expression: {filter_expression}")
            gdf = gdf.query(filter_expression)
            logger.info(f"After filtering: {len(gdf)} features")

        # Define output file path
        base_path = os.path.splitext(input_file)[0]

        if output_format == "geojson":
            output_file = f"{base_path}.geojson"
            logger.info(f"Converting to GeoJSON: {output_file}")
            gdf.to_file(output_file, driver="GeoJSON")
        elif output_format == "parquet":
            output_file = f"{base_path}.parquet"
            logger.info(f"Converting to Parquet: {output_file}")
            gdf.to_parquet(output_file)
        elif output_format == "shapefile":
            output_file = f"{base_path}.shp"
            logger.info(f"Converting to Shapefile: {output_file}")
            gdf.to_file(output_file)
        elif output_format == "csv":
            output_file = f"{base_path}.csv"
            logger.info(f"Converting to CSV: {output_file}")

            # For CSV, we need to convert geometry to WKT
            gdf["geometry_wkt"] = gdf.geometry.apply(lambda g: g.wkt)

            # Save to CSV with geometry as WKT
            gdf.drop(columns=["geometry"]).to_csv(output_file, index=False)
        else:
            raise ValueError(f"Unsupported output format: {output_format}")

        return output_file

    except Exception as e:
        logger.error(f"Error converting data: {str(e)}")
        raise


def extract_building_stats(data: str) -> Dict[str, Any]:
    """Extract statistics from the building data.

    Args:
        data: Path to the GeoJSON file or GeoDataFrame containing building data.

    Returns:
        Dictionary with statistics.
    """
    try:
        # Read the GeoJSON file

        if isinstance(data, gpd.GeoDataFrame):
            gdf = data
        else:

            gdf = gpd.read_file(data)

        # Calculate statistics
        bbox = gdf.total_bounds.tolist()
        # Convert numpy values to Python native types
        bbox = [float(x) for x in bbox]

        stats = {
            "total_buildings": int(len(gdf)),
            "has_height": (
                int(gdf["height"].notna().sum()) if "height" in gdf.columns else 0
            ),
            "has_name": (
                int(gdf["names.common.value"].notna().sum())
                if "names.common.value" in gdf.columns
                else 0
            ),
            "bbox": bbox,
        }

        return stats

    except Exception as e:
        logger.error(f"Error extracting statistics: {str(e)}")
        return {"error": str(e)}


def download_pc_stac_item(
    item_url: str,
    bands: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    show_progress: bool = True,
    merge_bands: bool = False,
    merged_filename: Optional[str] = None,
    overwrite: bool = False,
    cell_size: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Downloads a STAC item from Microsoft Planetary Computer with specified bands.

    This function fetches a STAC item by URL, signs the assets using Planetary Computer
    credentials, and downloads the specified bands with a progress bar. Can optionally
    merge bands into a single multi-band GeoTIFF.

    Args:
        item_url (str): The URL of the STAC item to download.
        bands (list, optional): List of specific bands to download (e.g., ['B01', 'B02']).
                               If None, all available bands will be downloaded.
        output_dir (str, optional): Directory to save downloaded bands. If None,
                                   bands are returned as xarray DataArrays.
        show_progress (bool, optional): Whether to display a progress bar. Default is True.
        merge_bands (bool, optional): Whether to merge downloaded bands into a single
                                     multi-band GeoTIFF file. Default is False.
        merged_filename (str, optional): Filename for the merged bands. If None and
                                        merge_bands is True, uses "{item_id}_merged.tif".
        overwrite (bool, optional): Whether to overwrite existing files. Default is False.
        cell_size (float, optional): Resolution in meters for the merged output. If None,
                                    uses the resolution of the first band.

    Returns:
        dict: Dictionary mapping band names to their corresponding xarray DataArrays
              or file paths if output_dir is provided. If merge_bands is True, also
              includes a 'merged' key with the path to the merged file.

    Raises:
        ValueError: If the item cannot be retrieved or a requested band is not available.
    """
    from rasterio.enums import Resampling

    # Get the collection and item ID from the URL path (ignoring query/trailing slash)
    parsed_item_url = urlparse(item_url)
    path_parts = [part for part in parsed_item_url.path.split("/") if part]
    try:
        col_idx = path_parts.index("collections")
        items_idx = path_parts.index("items", col_idx + 1)
        collection = unquote(path_parts[col_idx + 1])
        item_id = unquote(path_parts[items_idx + 1])
    except (ValueError, IndexError) as exc:
        raise ValueError(
            f"Invalid Planetary Computer STAC item URL: {item_url!r}"
        ) from exc
    _validate_filename_component(item_id, "item_id")

    # Connect to the Planetary Computer STAC API
    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )

    # Search for the specific item
    search = catalog.search(collections=[collection], ids=[item_id])

    # Get the first item from the search results
    items = list(search.items())
    if not items:
        raise ValueError(f"Item with ID {item_id} not found")

    item = items[0]

    # Determine which bands to download
    available_assets = list(item.assets.keys())

    if bands is None:
        # If no bands specified, download all band assets
        bands_to_download = [
            asset for asset in available_assets if asset.startswith("B")
        ]
    else:
        # Verify all requested bands exist
        missing_bands = [band for band in bands if band not in available_assets]
        if missing_bands:
            raise ValueError(
                f"The following bands are not available: {missing_bands}. "
                f"Available assets are: {available_assets}"
            )
        bands_to_download = bands

    # Create output directory if specified and doesn't exist
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    result = {}
    band_data_arrays = []
    resampled_arrays = []
    band_names = []  # Track band names in order

    # Set up progress bar
    progress_iter = (
        tqdm(bands_to_download, desc="Downloading bands")
        if show_progress
        else bands_to_download
    )

    # Download each requested band
    try:
        for band in progress_iter:
            if band not in item.assets:
                if show_progress and not isinstance(progress_iter, list):
                    progress_iter.write(
                        f"Warning: Band {band} not found in assets, skipping."
                    )
                continue

            band_url = item.assets[band].href
            safe_item_id = _validate_filename_component(str(item.id), "item_id")
            safe_band = _validate_filename_component(str(band), "band")

            if output_dir:
                file_path = os.path.join(output_dir, f"{safe_item_id}_{safe_band}.tif")

                # Check if file exists and skip if overwrite is False
                if os.path.exists(file_path) and not overwrite:
                    if show_progress and not isinstance(progress_iter, list):
                        progress_iter.write(
                            f"File {file_path} already exists, skipping (use overwrite=True to force download)."
                        )
                    # Still need to open the file to get the data for merging
                    if merge_bands:
                        band_data = rxr.open_rasterio(file_path)
                        band_data_arrays.append((band, band_data))
                        band_names.append(band)
                    result[band] = file_path
                    continue

            if show_progress and not isinstance(progress_iter, list):
                progress_iter.set_description(f"Downloading {band}")

            if output_dir and not merge_bands:
                file_path = os.path.join(output_dir, f"{safe_item_id}_{safe_band}.tif")
                with rxr.open_rasterio(band_url) as band_data:
                    band_data.rio.to_raster(file_path)
                result[band] = file_path
            else:
                band_data = rxr.open_rasterio(band_url)

                # Store the data array for potential merging later
                if merge_bands:
                    band_data_arrays.append((band, band_data))
                    band_names.append(band)

                if output_dir:
                    file_path = os.path.join(
                        output_dir, f"{safe_item_id}_{safe_band}.tif"
                    )
                    band_data.rio.to_raster(file_path)
                    result[band] = file_path
                else:
                    result[band] = band_data

        # Merge bands if requested
        if merge_bands and output_dir:
            safe_item_id = _validate_filename_component(str(item.id), "item_id")
            if merged_filename is None:
                merged_filename = f"{safe_item_id}_merged.tif"

            merged_path = os.path.join(output_dir, merged_filename)

            # Check if merged file exists and skip if overwrite is False
            if os.path.exists(merged_path) and not overwrite:
                if show_progress:
                    logger.info(
                        "Merged file %s already exists, skipping (use overwrite=True to force creation).",
                        merged_path,
                    )
                result["merged"] = merged_path
            elif band_data_arrays:
                if show_progress:
                    logger.info("Resampling and merging bands...")

                # Establish reference grid from the first band (optionally at cell_size)
                ref_band = band_data_arrays[0][1]
                ref_res = abs(ref_band.rio.transform()[0])
                if cell_size is None:
                    target_res = ref_res
                    if show_progress:
                        logger.info("Using detected resolution: %sm", target_res)
                else:
                    target_res = float(cell_size)
                    if abs(ref_res - target_res) > 0.01:
                        ref_resampling = (
                            Resampling.bilinear
                            if ref_res < target_res
                            else Resampling.nearest
                        )
                        ref_band = ref_band.rio.reproject(
                            ref_band.rio.crs,
                            resolution=(target_res, target_res),
                            resampling=ref_resampling,
                        )
                        resampled_arrays.append(ref_band)

                # Align all bands onto the exact reference grid using reproject_match
                aligned_arrays = []
                for i, (band_name, data_array) in enumerate(band_data_arrays):
                    if show_progress:
                        logger.info("Processing band: %s", band_name)

                    if i == 0 and ref_band is not data_array:
                        aligned_arrays.append(ref_band)
                        continue

                    current_res = abs(data_array.rio.transform()[0])
                    needs_match = (
                        data_array.rio.crs != ref_band.rio.crs
                        or data_array.rio.transform() != ref_band.rio.transform()
                        or data_array.shape[-2:] != ref_band.shape[-2:]
                    )
                    if needs_match:
                        if show_progress:
                            logger.info(
                                "Resampling %s from %sm to %sm",
                                band_name,
                                current_res,
                                target_res,
                            )

                        # Use bilinear for downsampling (higher to lower resolution)
                        # Use nearest for upsampling (lower to higher resolution)
                        resampling_method = (
                            Resampling.bilinear
                            if current_res < target_res
                            else Resampling.nearest
                        )

                        resampled = data_array.rio.reproject_match(
                            ref_band,
                            resampling=resampling_method,
                        )
                        resampled_arrays.append(resampled)
                        aligned_arrays.append(resampled)
                    else:
                        aligned_arrays.append(data_array)

                if show_progress:
                    logger.info("Stacking bands...")

                # Concatenate all aligned arrays along the band dimension
                try:
                    merged_data = xr.concat(aligned_arrays, dim="band")

                    if show_progress:
                        logger.info("Writing merged data to %s...", merged_path)

                    # Add description metadata
                    merged_data.attrs["description"] = (
                        f"Multi-band image containing {', '.join(band_names)}"
                    )

                    # Create a dictionary mapping band indices to band names
                    band_descriptions = {}
                    for i, name in enumerate(band_names):
                        band_descriptions[i + 1] = name

                    # Write the merged data to file with band descriptions
                    merged_data.rio.to_raster(
                        merged_path,
                        tags={"BAND_NAMES": ",".join(band_names)},
                        descriptions=band_names,
                    )

                    result["merged"] = merged_path

                    if show_progress:
                        logger.info("Merged bands saved to: %s", merged_path)
                        logger.info(
                            "Band order in merged file: %s", ", ".join(band_names)
                        )
                except Exception as e:
                    if show_progress:
                        logger.error("Error during merging: %s", str(e))
                        logger.error("Error details: %s: %s", type(e).__name__, str(e))
                    raise
    finally:
        if output_dir:
            for _, data_array in band_data_arrays:
                with contextlib.suppress(Exception):
                    data_array.close()
            for data_array in resampled_arrays:
                with contextlib.suppress(Exception):
                    data_array.close()

    return result


def pc_collection_list(
    endpoint: str = "https://planetarycomputer.microsoft.com/api/stac/v1",
    detailed: bool = False,
    filter_by: Optional[str] = None,
    sort_by: str = "id",
) -> List[Dict[str, Any]]:
    """
    Retrieves and displays the list of available collections from Planetary Computer.

    This function connects to the Planetary Computer STAC API and retrieves the
    list of all available collections, with options to filter and sort the results.

    Args:
        endpoint (str, optional): STAC API endpoint URL.
            Defaults to "https://planetarycomputer.microsoft.com/api/stac/v1".
        detailed (bool, optional): Whether to return detailed information for each
            collection. If False, returns only basic info. Defaults to False.
        filter_by (dict, optional): Dictionary of field:value pairs to filter
            collections. For example, {"license": "CC-BY-4.0"}. Defaults to None.
        sort_by (str, optional): Field to sort the collections by.
            Defaults to "id".

    Returns:
        pandas.DataFrame: DataFrame containing collection information.

    Raises:
        ConnectionError: If there's an issue connecting to the API.
    """
    # Initialize the STAC client
    try:
        catalog = Client.open(endpoint)
    except Exception as e:
        raise ConnectionError(f"Failed to connect to STAC API at {endpoint}: {str(e)}")

    # Get all collections
    try:
        collections = list(catalog.get_collections())
    except Exception as e:
        raise Exception(f"Error retrieving collections: {str(e)}")

    # Basic info to extract from all collections
    collection_info = []

    # Extract information based on detail level
    for collection in collections:
        # Basic information always included
        info = {
            "id": collection.id,
            "title": collection.title or "No title",
            "description": (
                collection.description[:100] + "..."
                if collection.description and len(collection.description) > 100
                else collection.description
            ),
        }

        # Add detailed information if requested
        if detailed:
            # Get temporal extent if available
            temporal_extent = "Unknown"
            if collection.extent and collection.extent.temporal:
                interval = (
                    collection.extent.temporal.intervals[0]
                    if collection.extent.temporal.intervals
                    else None
                )
                if interval:
                    start = interval[0] or "Unknown Start"
                    end = interval[1] or "Present"
                    if isinstance(start, datetime.datetime):
                        start = start.strftime("%Y-%m-%d")
                    if isinstance(end, datetime.datetime):
                        end = end.strftime("%Y-%m-%d")
                    temporal_extent = f"{start} to {end}"

            # Add additional details
            info.update(
                {
                    "license": collection.license or "Unknown",
                    "keywords": (
                        ", ".join(collection.keywords)
                        if collection.keywords
                        else "None"
                    ),
                    "temporal_extent": temporal_extent,
                    "asset_count": len(collection.assets) if collection.assets else 0,
                    "providers": (
                        ", ".join([p.name for p in collection.providers])
                        if collection.providers
                        else "Unknown"
                    ),
                }
            )

            # Add spatial extent if available
            if collection.extent and collection.extent.spatial:
                info["bbox"] = (
                    str(collection.extent.spatial.bboxes[0])
                    if collection.extent.spatial.bboxes
                    else "Unknown"
                )

        collection_info.append(info)

    # Convert to DataFrame for easier filtering and sorting
    df = pd.DataFrame(collection_info)

    # Apply filtering if specified
    if filter_by:
        for field, value in filter_by.items():
            if field in df.columns:
                df = df[df[field].astype(str).str.contains(value, case=False, na=False)]

    # Apply sorting
    if sort_by in df.columns:
        df = df.sort_values(by=sort_by)

    logger.info("Retrieved %d collections from Planetary Computer", len(df))

    # # Print a nicely formatted table
    # if not df.empty:
    #     print("\nAvailable collections:")
    #     print(tabulate(df, headers="keys", tablefmt="grid", showindex=False))

    return df


def pc_stac_search(
    collection: str,
    bbox: Optional[List[float]] = None,
    time_range: Optional[str] = None,
    query: Optional[Dict[str, Any]] = None,
    limit: int = 10,
    max_items: Optional[int] = None,
    quiet: bool = False,
    endpoint: str = "https://planetarycomputer.microsoft.com/api/stac/v1",
    ids: Optional[List[str]] = None,
) -> List["pystac.Item"]:
    """
    Search for STAC items in the Planetary Computer catalog.

    This function queries the Planetary Computer STAC API to find items matching
    the specified criteria, including collection, bounding box, time range, and
    additional query parameters.

    Args:
        collection (str): The STAC collection ID to search within.
        bbox (list, optional): Bounding box coordinates [west, south, east, north].
            Defaults to None.
        time_range (str or tuple, optional): Time range as a string "start/end" or
            a tuple of (start, end) datetime objects. Defaults to None.
        query (dict, optional): Additional query parameters for filtering.
            Defaults to None.
        limit (int, optional): Number of items to return per page. Defaults to 10.
        max_items (int, optional): Maximum total number of items to return.
            Defaults to None (returns all matching items).
        quiet (bool, optional): Whether to suppress print statements. Defaults to False.
        endpoint (str, optional): STAC API endpoint URL.
            Defaults to "https://planetarycomputer.microsoft.com/api/stac/v1".
        ids (list, optional): List of specific STAC item IDs to retrieve.
            Defaults to None.

    Returns:
        list: List of STAC Item objects matching the search criteria.

    Raises:
        ValueError: If invalid parameters are provided.
        ConnectionError: If there's an issue connecting to the API.
    """
    import datetime

    # Initialize the STAC client
    try:
        catalog = Client.open(endpoint)
    except Exception as e:
        raise ConnectionError(f"Failed to connect to STAC API at {endpoint}: {str(e)}")

    # Process time_range if provided
    if time_range:
        if isinstance(time_range, tuple) and len(time_range) == 2:
            # Convert datetime objects to ISO format strings
            start, end = time_range
            if isinstance(start, datetime.datetime):
                start = start.isoformat()
            if isinstance(end, datetime.datetime):
                end = end.isoformat()
            time_str = f"{start}/{end}"
        elif isinstance(time_range, str):
            time_str = time_range
        else:
            raise ValueError(
                "time_range must be a 'start/end' string or tuple of (start, end)"
            )
    else:
        time_str = None

    # Create the search object
    search_kwargs: Dict[str, Any] = {
        "collections": [collection],
        "bbox": bbox,
        "datetime": time_str,
        "query": query,
        "limit": limit,
    }
    if ids is not None:
        if len(ids) == 0:
            if not quiet:
                logger.info("Found 0 items matching search criteria")
            return []
        search_kwargs["ids"] = ids
    search = catalog.search(**search_kwargs)

    # Collect the items
    items = []
    try:
        # Use max_items if specified, otherwise get all items
        if max_items is not None:
            if max_items > 0:
                items_gen = search.items()
                for item in items_gen:
                    items.append(item)
                    if len(items) >= max_items:
                        break
        else:
            items = list(search.items())
    except Exception as e:
        raise Exception(f"Error retrieving search results: {str(e)}")

    if not quiet:
        logger.info("Found %d items matching search criteria", len(items))

    return items


def pc_stac_download(
    items: Union["pystac.Item", List["pystac.Item"]],
    output_dir: str = ".",
    assets: Optional[List[str]] = None,
    max_workers: int = 1,
    skip_existing: bool = True,
) -> Dict[str, Dict[str, str]]:
    """
    Download assets from STAC items retrieved from the Planetary Computer.

    This function downloads specified assets from a list of STAC items to the
    specified output directory. It supports parallel downloads and can skip
    already downloaded files.

    Args:
        items (list or pystac.Item): STAC Item object or list of STAC Item objects.
        output_dir (str, optional): Directory where assets will be saved.
            Defaults to current directory.
        assets (list, optional): List of asset keys to download. If None,
            downloads all available assets. Defaults to None.
        max_workers (int, optional): Maximum number of concurrent download threads.
            Defaults to 1.
        skip_existing (bool, optional): Skip download if the file already exists.
            Defaults to True.

    Returns:
        dict: Dictionary mapping STAC item IDs to dictionaries of their downloaded
            assets {asset_key: file_path}.

    Raises:
        TypeError: If items is not a STAC Item or list of STAC Items.
        IOError: If there's an error writing the downloaded assets to disk.
    """

    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Handle single item case
    if isinstance(items, pystac.Item) or isinstance(items, str):
        items = [items]
    elif not isinstance(items, list):
        raise TypeError("items must be a STAC Item or list of STAC Items")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Function to download a single asset (signs original unsigned item inside
    # the worker so each download starts with fresh SAS credentials)
    def download_asset(
        unsigned_item: "pystac.Item", asset_key: str, asset: "pystac.Asset"
    ) -> Tuple[str, Optional[str]]:
        item_id = unsigned_item.id

        # Derive file extension from media type or unsigned asset URL path
        parsed_asset_url = urlparse(asset.href)
        # Determine output filename
        if asset.media_type:
            # Use appropriate file extension based on media type
            if "tiff" in asset.media_type or "geotiff" in asset.media_type:
                ext = ".tif"
            elif "jpeg" in asset.media_type:
                ext = ".jpg"
            elif "png" in asset.media_type:
                ext = ".png"
            elif "json" in asset.media_type:
                ext = ".json"
            else:
                # Default extension based on the original URL path
                ext = os.path.splitext(parsed_asset_url.path)[1] or ".data"
        else:
            # Default extension based on the original URL path
            ext = os.path.splitext(parsed_asset_url.path)[1] or ".data"

        safe_item_id = _validate_filename_component(str(item_id), "item_id")
        safe_asset_key = _validate_filename_component(str(asset_key), "asset_key")
        if "\x00" in ext or "/" in ext or "\\" in ext or ".." in ext:
            ext = ".data"

        output_dir_real = os.path.realpath(output_dir)
        output_path = os.path.join(output_dir, f"{safe_item_id}_{safe_asset_key}{ext}")
        output_path_real = os.path.realpath(output_path)
        if not output_path_real.startswith(output_dir_real + os.sep):
            raise ValueError(
                f"Resolved output path {output_path!r} is outside the output directory."
            )

        # Skip if file exists and skip_existing is True
        if skip_existing and os.path.exists(output_path):
            logger.info("Skipping existing asset: %s -> %s", asset_key, output_path)
            return asset_key, output_path

        asset_url = asset.href
        try:
            try:
                download_with_progress(asset_url, output_path, timeout=(30, 300))
            except requests.HTTPError as http_err:
                status = getattr(
                    getattr(http_err, "response", None), "status_code", None
                )
                if status in (401, 403):
                    # Refresh SAS token from original unsigned item and retry once
                    refreshed_item = pc.sign(unsigned_item)
                    refreshed_url = refreshed_item.assets[asset_key].href
                    download_with_progress(
                        refreshed_url, output_path, timeout=(30, 300)
                    )
                else:
                    raise
            return asset_key, output_path
        except ValueError:
            raise
        except Exception as e:
            logger.error(
                "Error downloading %s for item %s: %s", asset_key, item_id, str(e)
            )
            return asset_key, None

    # Process all items and their assets
    results = {}

    for item in items:
        item_assets = {}
        if isinstance(item, str):
            item = pystac.Item.from_file(item)
        item_id = item.id
        logger.info("Processing STAC item: %s", item_id)

        # Sign item once before downloading its assets; workers refresh from the
        # original unsigned item on HTTP 401/403 if the SAS token expires mid-batch.
        try:
            signed_item = pc.sign(item)
        except Exception as e:
            logger.error("Error signing STAC item %s: %s", item_id, str(e))
            results[item_id] = item_assets
            continue

        # Determine which assets to download
        if assets:
            assets_to_download = {
                k: v for k, v in signed_item.assets.items() if k in assets
            }
            if not assets_to_download:
                logger.warning(
                    "None of the specified asset keys %s found in item %s",
                    assets,
                    item_id,
                )
                logger.warning(
                    "Available asset keys: %s", list(signed_item.assets.keys())
                )
                continue
        else:
            assets_to_download = signed_item.assets

        # Download assets concurrently
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all download tasks with the unsigned item for 401/403 refresh
            future_to_asset = {
                executor.submit(download_asset, item, asset_key, asset): (
                    asset_key,
                    asset,
                )
                for asset_key, asset in assets_to_download.items()
            }

            # Process results as they complete
            for future in as_completed(future_to_asset):
                asset_key, asset = future_to_asset[future]
                try:
                    key, path = future.result()
                    if path:
                        item_assets[key] = path
                except ValueError:
                    raise
                except Exception as e:
                    logger.error(
                        "Error processing asset %s for item %s: %s",
                        asset_key,
                        item_id,
                        str(e),
                    )

        results[item_id] = item_assets

    # Count total downloaded assets
    total_assets = sum(len(assets) for assets in results.values())
    logger.info("Downloaded %d assets for %d items", total_assets, len(results))

    return results


def pc_item_asset_list(item: Union[str, "pystac.Item"]) -> List[str]:
    """
    Retrieve the list of asset keys from a STAC item in the Planetary Computer catalog.

    Args:
        item (str): The URL of the STAC item.

    Returns:
        list: A list of asset keys available in the signed STAC item.
    """
    if isinstance(item, str):
        item = pystac.Item.from_file(item)

    if not isinstance(item, pystac.Item):
        raise ValueError("item_url must be a string (URL) or a pystac.Item object")

    return list(item.assets.keys())


def read_pc_item_asset(
    item: Union[str, "pystac.Item"],
    asset: str,
    output: Optional[str] = None,
    as_cog: bool = True,
    **kwargs: Any,
) -> "xr.Dataset":
    """
    Read a specific asset from a STAC item in the Planetary Computer catalog.

    Args:
        item (str): The URL of the STAC item.
        asset (str): The key of the asset to read.
        output (str, optional): If specified, the path to save the asset as a raster file.
        as_cog (bool, optional): If True, save the asset as a Cloud Optimized GeoTIFF (COG).

    Returns:
        xarray.DataArray: The data array for the specified asset.
    """
    if isinstance(item, str):
        item = pystac.Item.from_file(item)

    if not isinstance(item, pystac.Item):
        raise ValueError("item must be a string (URL) or a pystac.Item object")

    signed_item = pc.sign(item)

    if asset not in signed_item.assets:
        raise ValueError(
            f"Asset '{asset}' not found in item '{item.id}'. It has available assets: {list(signed_item.assets.keys())}"
        )

    asset_url = signed_item.assets[asset].href
    ds = rxr.open_rasterio(asset_url)

    if as_cog:
        kwargs["driver"] = "COG"  # Ensure the output is a Cloud Optimized GeoTIFF

    if output:
        logger.info("Saving asset '%s' to %s...", asset, output)
        ds.rio.to_raster(output, **kwargs)
        logger.info("Asset '%s' saved successfully.", asset)
    return ds


def view_pc_item(
    url: Optional[str] = None,
    collection: Optional[str] = None,
    item: Optional[str] = None,
    assets: Optional[Union[str, List[str]]] = None,
    bands: Optional[List[str]] = None,
    titiler_endpoint: Optional[str] = None,
    name: str = "STAC Item",
    attribution: str = "Planetary Computer",
    opacity: float = 1.0,
    shown: bool = True,
    fit_bounds: bool = True,
    layer_index: Optional[int] = None,
    backend: str = "folium",
    basemap: Optional[str] = None,
    map_args: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Any:
    """
    Visualize a STAC item from the Planetary Computer on an interactive map.

    This function allows users to display a STAC item on a map using either the
    `folium` or `ipyleaflet` backend. It supports adding basemaps, configuring
    map options, and customizing the visualization of the STAC item.

    Args:
        url (str, optional): URL of the STAC item to visualize. Defaults to None.
        collection (str, optional): The collection ID of the STAC item. Defaults to None.
        item (str or pystac.Item, optional): The STAC item or its ID. Defaults to None.
        assets (list, optional): List of asset keys to visualize. Defaults to None.
        bands (list, optional): List of specific bands to visualize. Defaults to None.
        titiler_endpoint (str, optional): URL of the Titiler endpoint for rendering. Defaults to None.
        name (str, optional): Name of the layer to display on the map. Defaults to "STAC Item".
        attribution (str, optional): Attribution text for the layer. Defaults to "Planetary Computer".
        opacity (float, optional): Opacity of the layer (0.0 to 1.0). Defaults to 1.0.
        shown (bool, optional): Whether the layer is visible by default. Defaults to True.
        fit_bounds (bool, optional): Whether to fit the map bounds to the layer. Defaults to True.
        layer_index (int, optional): Index of the layer in the map's layer stack. Defaults to None.
        backend (str, optional): Map backend to use ('folium' or 'ipyleaflet'). Defaults to "folium".
        basemap (str, optional): Name of the basemap to add to the map. Defaults to None.
        map_args (dict, optional): Additional arguments for configuring the map. Defaults to None.
        **kwargs: Additional keyword arguments passed to the `add_stac_layer` method.

    Returns:
        leafmap.Map: An interactive map with the STAC item visualized.

    Raises:
        ValueError: If an unsupported backend is specified.
    """
    if backend == "folium":
        import leafmap.foliumap as leafmap

    elif backend == "ipyleaflet":
        import leafmap.leafmap as leafmap

    else:
        raise ValueError(
            f"Unsupported backend: {backend}. Supported backends are 'folium' and 'ipyleaflet'."
        )

    if map_args is None:
        map_args = {}

    if "draw_control" not in map_args:
        map_args["draw_control"] = False

    if url is not None:

        item = pystac.Item.from_file(url)

    if isinstance(item, pystac.Item):
        collection = item.collection_id
        if assets is None:
            assets = [list(item.assets.keys())[0]]
        item = item.id

    m = leafmap.Map(**map_args)
    if basemap is not None:
        m.add_basemap(basemap)
    m.add_stac_layer(
        collection=collection,
        item=item,
        assets=assets,
        bands=bands,
        titiler_endpoint=titiler_endpoint,
        name=name,
        attribution=attribution,
        opacity=opacity,
        shown=shown,
        fit_bounds=fit_bounds,
        layer_index=layer_index,
        **kwargs,
    )
    return m


def view_pc_items(
    urls: Optional[List[str]] = None,
    collection: Optional[str] = None,
    items: Optional[List[str]] = None,
    assets: Optional[Union[str, List[str]]] = None,
    bands: Optional[List[str]] = None,
    titiler_endpoint: Optional[str] = None,
    attribution: str = "Planetary Computer",
    opacity: float = 1.0,
    shown: bool = True,
    fit_bounds: bool = True,
    layer_index: Optional[int] = None,
    backend: str = "folium",
    basemap: Optional[str] = None,
    map_args: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Any:
    """
    Visualize multiple STAC items from the Planetary Computer on an interactive map.

    This function allows users to display multiple STAC items on a map using either
    the `folium` or `ipyleaflet` backend. It supports adding basemaps, configuring
    map options, and customizing the visualization of the STAC items.

    Args:
        urls (list, optional): List of URLs of the STAC items to visualize. Defaults to None.
        collection (str, optional): The collection ID of the STAC items. Defaults to None.
        items (list or str, optional): List of STAC items or their IDs. Defaults to None.
        assets (list, optional): List of asset keys to visualize. Defaults to None.
        bands (list, optional): List of specific bands to visualize. Defaults to None.
        titiler_endpoint (str, optional): URL of the Titiler endpoint for rendering. Defaults to None.
        attribution (str, optional): Attribution text for the layers. Defaults to "Planetary Computer".
        opacity (float, optional): Opacity of the layers (0.0 to 1.0). Defaults to 1.0.
        shown (bool, optional): Whether the layers are visible by default. Defaults to True.
        fit_bounds (bool, optional): Whether to fit the map bounds to the layers. Defaults to True.
        layer_index (int, optional): Index of the layers in the map's layer stack. Defaults to None.
        backend (str, optional): Map backend to use ('folium' or 'ipyleaflet'). Defaults to "folium".
        basemap (str, optional): Name of the basemap to add to the map. Defaults to None.
        map_args (dict, optional): Additional arguments for configuring the map. Defaults to None.
        **kwargs: Additional keyword arguments passed to the `add_stac_layer` method.

    Returns:
        leafmap.Map: An interactive map with the STAC items visualized.

    Raises:
        ValueError: If an unsupported backend is specified.
    """
    if backend == "folium":
        import leafmap.foliumap as leafmap

    elif backend == "ipyleaflet":
        import leafmap.leafmap as leafmap

    else:
        raise ValueError(
            f"Unsupported backend: {backend}. Supported backends are 'folium' and 'ipyleaflet'."
        )

    if map_args is None:
        map_args = {}

    if "draw_control" not in map_args:
        map_args["draw_control"] = False

    if urls is not None:
        items = [pystac.Item.from_file(url) for url in urls]

    if isinstance(items, str):
        items = [pystac.Item.from_file(items)]
    m = leafmap.Map(**map_args)

    if basemap is not None:
        m.add_basemap(basemap)
    if isinstance(items, list):

        for item in items:

            if isinstance(item, pystac.Item):
                item_collection = item.collection_id
                if assets is None:
                    asset_keys = list(item.assets.keys())
                    item_assets = [asset_keys[0]] if asset_keys else None
                else:
                    item_assets = assets
                item_id = item.id

                m.add_stac_layer(
                    collection=item_collection,
                    item=item_id,
                    assets=item_assets,
                    bands=bands,
                    titiler_endpoint=titiler_endpoint,
                    name=item_id,
                    attribution=attribution,
                    opacity=opacity,
                    shown=shown,
                    fit_bounds=fit_bounds,
                    layer_index=layer_index,
                    **kwargs,
                )
    return m


# ===========================================================================
# Provider-agnostic STAC search and AOI-clipped download
# ===========================================================================

STAC_ENDPOINTS: Dict[str, str] = {
    "planetary_computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "earth_search": "https://earth-search.aws.element84.com/v1",
    "nasa_cmr": "https://cmr.earthdata.nasa.gov/stac/LPCLOUD",
    "usgs_landsat": "https://landsatlook.usgs.gov/stac-server",
}


def _resolve_stac_endpoint(endpoint: str) -> Tuple[str, bool]:
    """Resolve a provider alias or custom STAC URL into ``(url, is_planetary_computer)``."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("endpoint must be a non-empty provider name or URL.")

    cleaned = endpoint.strip()
    key = cleaned.lower()
    if key in STAC_ENDPOINTS:
        return STAC_ENDPOINTS[key], key == "planetary_computer"

    if cleaned.startswith(("http://", "https://")):
        _validate_url(cleaned)
        host = urlparse(cleaned).netloc.lower()
        is_pc = "planetarycomputer.microsoft.com" in host
        return cleaned, is_pc

    raise ValueError(
        f"Unknown STAC endpoint {endpoint!r}. Use a registered provider "
        f"({sorted(STAC_ENDPOINTS.keys())}) or a full http(s):// STAC API URL."
    )


def _get_pc_signer(required: bool = False) -> Any:
    """Return the ``planetary_computer`` module if available, or raise if required."""
    if pc is not None:
        return pc
    try:
        import planetary_computer as _pc

        return _pc
    except ImportError as exc:
        if required:
            raise ImportError(
                "The 'planetary-computer' package is required when sign_urls=True. "
                "Install it with: pip install planetary-computer"
            ) from exc
        return None


def _parse_stac_aoi(aoi: Any, aoi_crs: str = "EPSG:4326") -> Tuple[Any, str]:
    """Parse an AOI specification into ``(shapely_geometry, crs_string)``."""
    from shapely.geometry import shape
    from shapely.geometry.base import BaseGeometry
    from shapely.ops import unary_union

    if isinstance(aoi, BaseGeometry):
        if aoi.is_empty:
            raise ValueError("AOI geometry is empty.")
        return aoi, aoi_crs

    if isinstance(aoi, gpd.GeoDataFrame):
        if aoi.empty:
            raise ValueError("AOI GeoDataFrame is empty.")
        geom = unary_union(
            [g for g in aoi.geometry if g is not None and not g.is_empty]
        )
        resolved_crs = aoi.crs.to_string() if aoi.crs is not None else aoi_crs
        return geom, resolved_crs

    if isinstance(aoi, (list, tuple)) and len(aoi) == 4:
        minx, miny, maxx, maxy = (float(v) for v in aoi)
        if minx >= maxx or miny >= maxy:
            raise ValueError(
                f"Invalid AOI bbox {aoi!r}: expected [minx, miny, maxx, maxy] "
                "with minx < maxx and miny < maxy."
            )
        return box(minx, miny, maxx, maxy), aoi_crs

    if isinstance(aoi, dict):
        gtype = aoi.get("type")
        if gtype == "FeatureCollection":
            geoms = [
                shape(feat["geometry"])
                for feat in aoi.get("features", [])
                if feat.get("geometry") is not None
            ]
            if not geoms:
                raise ValueError("GeoJSON FeatureCollection contains no geometries.")
            return unary_union(geoms), aoi_crs
        if gtype == "Feature":
            if aoi.get("geometry") is None:
                raise ValueError("GeoJSON Feature has no geometry.")
            return shape(aoi["geometry"]), aoi_crs
        return shape(aoi), aoi_crs

    if isinstance(aoi, (str, os.PathLike)):
        path_str = os.fspath(aoi)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"AOI vector file not found: {path_str}")
        ext = os.path.splitext(path_str)[1].lower()
        if ext in (".parquet", ".pq", ".geoparquet"):
            gdf = gpd.read_parquet(path_str)
        else:
            gdf = gpd.read_file(path_str)
        if gdf.empty:
            raise ValueError(f"AOI vector file is empty: {path_str}")
        geom = unary_union(
            [g for g in gdf.geometry if g is not None and not g.is_empty]
        )
        resolved_crs = gdf.crs.to_string() if gdf.crs is not None else aoi_crs
        return geom, resolved_crs

    raise ValueError(
        f"Unsupported AOI type {type(aoi).__name__}. Expected [minx, miny, maxx, maxy], "
        "Shapely geometry, GeoJSON dict, GeoDataFrame, or vector file path."
    )


def stac_search(
    endpoint: str = "planetary_computer",
    collection: Optional[Union[str, List[str]]] = None,
    bbox: Optional[List[float]] = None,
    intersects: Optional[Any] = None,
    time_range: Optional[Union[str, Tuple[Any, Any]]] = None,
    query: Optional[Dict[str, Any]] = None,
    ids: Optional[List[str]] = None,
    max_items: Optional[int] = 100,
    sign_urls: Optional[bool] = None,
    headers: Optional[Dict[str, str]] = None,
    **kwargs: Any,
) -> List["pystac.Item"]:
    """Search any STAC API catalog using a provider name or custom endpoint URL.

    Supports built-in endpoints in :data:`STAC_ENDPOINTS`
    (``"planetary_computer"``, ``"earth_search"``, ``"nasa_cmr"``,
    ``"usgs_landsat"``) as well as any custom ``https://...`` STAC API URL.
    Planetary Computer SAS URL signing is attached automatically only when
    querying Planetary Computer (or when ``sign_urls=True``) and never crashes
    on other providers if ``planetary-computer`` is not installed.

    Args:
        endpoint: Registered provider key in :data:`STAC_ENDPOINTS` or a full
            STAC API URL. Defaults to ``"planetary_computer"``.
        collection: STAC collection ID or list of collection IDs to search.
        bbox: Bounding box ``[west, south, east, north]`` in WGS84.
        intersects: Geometry to intersect (Shapely geometry, GeoJSON dict, or
            vector file path).
        time_range: Time range string ``"start/end"`` or a 2-tuple of
            ``(start, end)`` strings or ``datetime`` objects.
        query: Optional STAC query filter dictionary.
        ids: Optional list of specific STAC item IDs.
        max_items: Maximum number of items to return (``None`` for all).
            Defaults to ``100``.
        sign_urls: Whether to sign asset URLs using Planetary Computer. When
            ``None``, defaults to ``True`` for ``"planetary_computer"`` and
            ``False`` for all other endpoints.
        headers: Optional HTTP headers dict passed to ``pystac_client.Client.open``.
        **kwargs: Additional keyword arguments passed to ``catalog.search(...)``.

    Returns:
        list: List of matching ``pystac.Item`` instances.

    Raises:
        ValueError: If ``endpoint`` or ``time_range`` is invalid.
        ConnectionError: If connecting to the STAC catalog fails.
    """
    from shapely.geometry import mapping
    from shapely.geometry.base import BaseGeometry

    url, is_pc = _resolve_stac_endpoint(endpoint)
    should_sign = is_pc if sign_urls is None else bool(sign_urls)

    modifier = None
    if should_sign:
        pc_mod = _get_pc_signer(required=bool(sign_urls is True))
        if pc_mod is not None:
            modifier = pc_mod.sign_inplace
        else:
            logger.warning(
                "planetary-computer is not installed; skipping automatic URL signing."
            )

    open_kwargs: Dict[str, Any] = {}
    if modifier is not None:
        open_kwargs["modifier"] = modifier
    if headers is not None:
        open_kwargs["headers"] = headers

    try:
        catalog = Client.open(url, **open_kwargs)
    except Exception as exc:
        raise ConnectionError(f"Failed to connect to STAC API at {url}: {exc}") from exc

    # Normalize time_range
    time_str: Optional[str] = None
    if time_range is not None:
        if isinstance(time_range, (tuple, list)) and len(time_range) == 2:
            start, end = time_range
            if isinstance(start, (datetime.datetime, datetime.date)):
                start = start.isoformat()
            if isinstance(end, (datetime.datetime, datetime.date)):
                end = end.isoformat()
            time_str = f"{start}/{end}"
        elif isinstance(time_range, str):
            time_str = time_range
        else:
            raise ValueError(
                "time_range must be a 'start/end' string or a 2-tuple of (start, end)."
            )

    # Normalize intersects
    intersects_param = intersects
    if isinstance(intersects, BaseGeometry):
        intersects_param = mapping(intersects)
    elif isinstance(intersects, (str, os.PathLike)):
        geom, _ = _parse_stac_aoi(intersects)
        intersects_param = mapping(geom)

    search_kwargs: Dict[str, Any] = dict(kwargs)
    if collection is not None:
        if isinstance(collection, str):
            search_kwargs["collections"] = [collection]
        else:
            search_kwargs["collections"] = list(collection)
    if bbox is not None:
        search_kwargs["bbox"] = list(bbox)
    if intersects_param is not None:
        search_kwargs["intersects"] = intersects_param
    if time_str is not None:
        search_kwargs["datetime"] = time_str
    if query is not None:
        search_kwargs["query"] = query
    if ids is not None:
        if len(ids) == 0:
            return []
        search_kwargs["ids"] = list(ids)
    if max_items is not None:
        search_kwargs.setdefault("max_items", max_items)

    search = catalog.search(**search_kwargs)

    items: List[pystac.Item] = []
    if max_items is not None:
        if max_items > 0:
            for item in search.items():
                items.append(item)
                if len(items) >= max_items:
                    break
    else:
        items = list(search.items())

    logger.info("STAC search at %s returned %d items", url, len(items))
    return items


def stac_download_aoi(
    items: Union["pystac.Item", List["pystac.Item"], str],
    aoi: Any,
    output_dir: str = ".",
    assets: Optional[List[str]] = None,
    aoi_crs: str = "EPSG:4326",
    endpoint: str = "planetary_computer",
    sign_urls: Optional[bool] = None,
    dst_crs: Optional[Any] = None,
    resolution: Optional[Union[float, Tuple[float, float]]] = None,
    clip_to_aoi: bool = True,
    cog: bool = True,
    skip_existing: bool = True,
    max_workers: int = 4,
    **kwargs: Any,
) -> Dict[str, Dict[str, str]]:
    """Download STAC raster assets clipped directly to an AOI via windowed COG reads.

    Instead of downloading entire scenes, opens each Cloud Optimized GeoTIFF
    asset via ``rasterio.open(href)``, projects the AOI into the asset's native
    CRS, reads only the intersecting pixel window via HTTP range requests (or
    local disk window), optionally masks pixels outside the exact polygon
    boundary, optionally reprojects/resamples, and writes the clipped output
    atomically as a COG or GeoTIFF.

    Args:
        items: A ``pystac.Item``, list of ``pystac.Item`` objects, or STAC item
            JSON path/URL(s).
        aoi: Area of Interest as ``[minx, miny, maxx, maxy]``, Shapely geometry,
            GeoJSON dict, ``GeoDataFrame``, or vector file path.
        output_dir: Directory where clipped rasters are saved. Defaults to
            ``"."``.
        assets: Optional list of asset keys to download. When ``None``, all
            raster assets in each item are processed.
        aoi_crs: CRS of ``aoi`` when not embedded in the input (e.g. bbox or
            Shapely geometry). Defaults to ``"EPSG:4326"``.
        endpoint: STAC provider name or URL (used to decide default URL signing).
            Defaults to ``"planetary_computer"``.
        sign_urls: Whether to sign STAC items with Planetary Computer before
            opening assets. When ``None``, defaults to ``True`` for Planetary
            Computer endpoints with remote HTTP(S) hrefs and ``False`` otherwise.
        dst_crs: Optional destination CRS to reproject the clipped raster into.
        resolution: Optional output pixel resolution (scalar or ``(x_res, y_res)``)
            when reprojecting/resampling.
        clip_to_aoi: If ``True``, mask pixels outside the exact AOI polygon
            with nodata. Defaults to ``True``.
        cog: If ``True``, write outputs via :func:`geoai.utils.raster.write_cog`;
            otherwise write standard tiled GeoTIFFs atomically. Defaults to
            ``True``.
        skip_existing: Skip downloading if the output file already exists.
            Defaults to ``True``.
        max_workers: Number of concurrent worker threads. Defaults to ``4``.
        **kwargs: Additional options forwarded to :func:`write_cog` (e.g.
            ``compress``, ``blocksize``, ``overview_resampling``, ``all_touched``).

    Returns:
        dict: Nested mapping ``{item_id: {asset_key: output_path}}``.
    """
    import math
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import (
        Resampling,
        calculate_default_transform,
        reproject,
        transform_bounds,
        transform_geom,
    )
    from rasterio.windows import Window, from_bounds
    from shapely.geometry import mapping

    from .utils.raster import write_cog

    if isinstance(items, (pystac.Item, str)):
        item_list: List[Any] = [items]
    elif isinstance(items, (list, tuple)):
        item_list = list(items)
    else:
        raise TypeError(
            "items must be a pystac.Item, path/URL string, or list of items."
        )

    aoi_geom, resolved_aoi_crs = _parse_stac_aoi(aoi, aoi_crs=aoi_crs)
    aoi_geojson = mapping(aoi_geom)
    aoi_bounds = aoi_geom.bounds

    _, is_pc = _resolve_stac_endpoint(endpoint)
    all_touched = bool(kwargs.pop("all_touched", False))
    resampling_name = str(kwargs.pop("resampling", "bilinear")).lower()
    reproj_resampling = getattr(Resampling, resampling_name, Resampling.bilinear)

    os.makedirs(output_dir, exist_ok=True)
    output_dir_real = os.path.realpath(output_dir)

    def _is_remote_href(href: str) -> bool:
        return isinstance(href, str) and href.startswith(("http://", "https://"))

    def _download_single_asset(
        item_obj: "pystac.Item", asset_key: str, asset_obj: "pystac.Asset"
    ) -> Tuple[str, Optional[str]]:
        safe_item_id = _validate_filename_component(str(item_obj.id), "item_id")
        safe_asset_key = _validate_filename_component(str(asset_key), "asset_key")
        output_path = os.path.join(output_dir, f"{safe_item_id}_{safe_asset_key}.tif")
        output_path_real = os.path.realpath(output_path)
        if not output_path_real.startswith(output_dir_real + os.sep):
            raise ValueError(
                f"Resolved output path {output_path!r} escapes output_dir {output_dir!r}."
            )

        if skip_existing and os.path.exists(output_path):
            logger.info("Skipping existing AOI asset: %s -> %s", asset_key, output_path)
            return asset_key, output_path

        href = asset_obj.href
        with rasterio.open(href) as src:
            src_crs = src.crs
            if (
                src_crs is not None
                and resolved_aoi_crs is not None
                and str(src_crs) != str(resolved_aoi_crs)
            ):
                minx, miny, maxx, maxy = transform_bounds(
                    resolved_aoi_crs, src_crs, *aoi_bounds, densify_pts=21
                )
                src_aoi_geojson = transform_geom(resolved_aoi_crs, src_crs, aoi_geojson)
            else:
                minx, miny, maxx, maxy = aoi_bounds
                src_aoi_geojson = aoi_geojson

            raw_win = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
            full_win = Window(0, 0, src.width, src.height)
            try:
                clamped = raw_win.intersection(full_win)
            except rasterio.errors.WindowError:
                logger.warning(
                    "AOI does not intersect asset '%s' of item '%s'; skipping.",
                    asset_key,
                    item_obj.id,
                )
                return asset_key, None

            eps = 1e-9
            col_start = max(0, int(math.floor(clamped.col_off + eps)))
            row_start = max(0, int(math.floor(clamped.row_off + eps)))
            col_stop = min(
                src.width, int(math.ceil(clamped.col_off + clamped.width - eps))
            )
            row_stop = min(
                src.height, int(math.ceil(clamped.row_off + clamped.height - eps))
            )
            if col_stop <= col_start or row_stop <= row_start:
                logger.warning(
                    "AOI window is empty for asset '%s' of item '%s'; skipping.",
                    asset_key,
                    item_obj.id,
                )
                return asset_key, None

            win = Window(
                col_start, row_start, col_stop - col_start, row_stop - row_start
            )
            data = src.read(window=win)
            out_transform = src.window_transform(win)
            out_crs = src_crs
            out_nodata = src.nodata

            # Mask pixels outside exact polygon boundary when requested
            if clip_to_aoi:
                outside_mask = geometry_mask(
                    [src_aoi_geojson],
                    out_shape=(data.shape[1], data.shape[2]),
                    transform=out_transform,
                    invert=False,
                    all_touched=all_touched,
                )
                if outside_mask.any():
                    if out_nodata is None:
                        if np.issubdtype(data.dtype, np.floating):
                            out_nodata = float("nan")
                        else:
                            out_nodata = 0
                    data = data.copy()
                    data[:, outside_mask] = out_nodata

            # Optional reprojection or resolution resampling
            if dst_crs is not None or resolution is not None:
                target_crs = dst_crs if dst_crs is not None else out_crs
                if target_crs is None:
                    raise ValueError(
                        "Cannot reproject/resample raster without a valid source or destination CRS."
                    )
                win_bounds = rasterio.windows.bounds(win, src.transform)
                res_param = (
                    (float(resolution), float(resolution))
                    if isinstance(resolution, (int, float))
                    else resolution
                )
                new_transform, new_w, new_h = calculate_default_transform(
                    out_crs,
                    target_crs,
                    data.shape[2],
                    data.shape[1],
                    *win_bounds,
                    resolution=res_param,
                )
                fill_val = (
                    out_nodata
                    if out_nodata is not None
                    else (float("nan") if np.issubdtype(data.dtype, np.floating) else 0)
                )
                reprojected = np.full(
                    (data.shape[0], new_h, new_w), fill_val, dtype=data.dtype
                )
                for band_idx in range(data.shape[0]):
                    reproject(
                        source=data[band_idx],
                        destination=reprojected[band_idx],
                        src_transform=out_transform,
                        src_crs=out_crs,
                        src_nodata=out_nodata,
                        dst_transform=new_transform,
                        dst_crs=target_crs,
                        dst_nodata=out_nodata,
                        resampling=reproj_resampling,
                    )
                data = reprojected
                out_transform = new_transform
                out_crs = target_crs

        if cog:
            write_cog(
                data,
                output_path,
                transform=out_transform,
                crs=out_crs,
                nodata=out_nodata,
                **kwargs,
            )
        else:
            fd, tmp_path = tempfile.mkstemp(
                dir=output_dir, prefix=".geoai_stac_", suffix=".tif"
            )
            os.close(fd)
            try:
                gtiff_profile = {
                    "driver": "GTiff",
                    "height": data.shape[1],
                    "width": data.shape[2],
                    "count": data.shape[0],
                    "dtype": str(data.dtype),
                    "crs": out_crs,
                    "transform": out_transform,
                    "compress": kwargs.get("compress", "DEFLATE"),
                    "tiled": True,
                }
                if out_nodata is not None:
                    gtiff_profile["nodata"] = out_nodata
                with rasterio.open(tmp_path, "w", **gtiff_profile) as dst:
                    dst.write(data)
                _apply_output_permissions(tmp_path, output_path)
                os.replace(tmp_path, output_path)
            except BaseException:
                if os.path.exists(tmp_path):
                    with contextlib.suppress(OSError):
                        os.remove(tmp_path)
                raise

        return asset_key, output_path

    results: Dict[str, Dict[str, str]] = {}
    for raw_item in item_list:
        item_obj = (
            pystac.Item.from_file(raw_item) if isinstance(raw_item, str) else raw_item
        )
        item_id = str(item_obj.id)
        item_results: Dict[str, str] = {}

        # Sign only when requested or Planetary Computer remote assets
        has_remote = any(_is_remote_href(a.href) for a in item_obj.assets.values())
        should_sign = (is_pc and has_remote) if sign_urls is None else bool(sign_urls)
        if should_sign:
            pc_mod = _get_pc_signer(required=bool(sign_urls is True))
            if pc_mod is not None:
                try:
                    item_obj = pc_mod.sign(item_obj)
                except Exception as exc:
                    logger.warning("Failed to sign STAC item '%s': %s", item_id, exc)

        if assets is not None:
            selected_assets = {k: v for k, v in item_obj.assets.items() if k in assets}
        else:
            selected_assets = dict(item_obj.assets)

        if not selected_assets:
            results[item_id] = item_results
            continue

        workers = max(1, int(max_workers))
        if workers == 1 or len(selected_assets) == 1:
            for a_key, a_obj in selected_assets.items():
                key, out_p = _download_single_asset(item_obj, a_key, a_obj)
                if out_p is not None:
                    item_results[key] = out_p
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _download_single_asset, item_obj, a_key, a_obj
                    ): a_key
                    for a_key, a_obj in selected_assets.items()
                }
                for future in as_completed(futures):
                    key, out_p = future.result()
                    if out_p is not None:
                        item_results[key] = out_p

        results[item_id] = item_results

    return results
