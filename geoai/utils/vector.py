"""Vector I/O and processing utilities."""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

import geopandas as gpd
import leafmap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from shapely.geometry import MultiPolygon, Polygon, box, mapping

from .conversion import coords_to_xy
from .download import download_file

__all__ = [
    "get_vector_info",
    "print_vector_info",
    "get_vector_info_ogr",
    "analyze_vector_attributes",
    "visualize_vector_by_attribute",
    "export_tiles_to_geojson",
    "add_geometric_properties",
    "vector_to_geojson",
    "geojson_to_coords",
    "boxes_to_vector",
    "geojson_to_xy",
    "smooth_vector",
    "write_vector",
]


_PARQUET_EXTENSIONS = (".parquet", ".pq", ".geoparquet")


def _read_vector_file(vector_path: str) -> gpd.GeoDataFrame:
    """Read a vector dataset, routing GeoParquet extensions to ``gpd.read_parquet``."""
    if os.fspath(vector_path).lower().endswith(_PARQUET_EXTENSIONS):
        return gpd.read_parquet(vector_path)
    return gpd.read_file(vector_path)


def get_vector_info(vector_path: str) -> Optional[Dict[str, Any]]:
    """Display basic information about a vector dataset using GeoPandas.

    Args:
        vector_path (str): Path to the vector file

    Returns:
        dict: Dictionary containing the basic information about the vector dataset
    """
    # Open the vector dataset
    gdf = _read_vector_file(vector_path)

    # Get basic metadata
    geom_col = gdf.geometry.name
    attribute_names = [col for col in gdf.columns if col != geom_col]
    info = {
        "file_path": vector_path,
        "driver": os.path.splitext(vector_path)[1][1:].upper(),  # Format from extension
        "feature_count": len(gdf),
        "crs": str(gdf.crs),
        "geometry_type": str(gdf.geom_type.value_counts().to_dict()),
        "attribute_count": len(attribute_names),
        "attribute_names": attribute_names,
        "bounds": gdf.total_bounds.tolist(),
    }

    # Add statistics about numeric attributes
    numeric_columns = gdf.select_dtypes(include=["number"]).columns
    attribute_stats = {}
    for col in numeric_columns:
        if col != geom_col:
            attribute_stats[col] = {
                "min": gdf[col].min(),
                "max": gdf[col].max(),
                "mean": gdf[col].mean(),
                "std": gdf[col].std(),
                "null_count": gdf[col].isna().sum(),
            }

    info["attribute_stats"] = attribute_stats

    return info


def print_vector_info(
    vector_path: str, show_preview: bool = True, figsize: Tuple[int, int] = (10, 8)
) -> Optional[Dict[str, Any]]:
    """Print formatted information about a vector dataset and optionally show a preview.

    Args:
        vector_path (str): Path to the vector file
        show_preview (bool, optional): Whether to display a visual preview of the vector data.
            Defaults to True.
        figsize (tuple, optional): Figure size as (width, height). Defaults to (10, 8).

    Returns:
        dict: Dictionary containing vector information if successful, None otherwise
    """
    try:
        info = get_vector_info(vector_path)

        # Print basic information
        print(f"===== VECTOR INFORMATION: {vector_path} =====")
        print(f"Driver: {info['driver']}")
        print(f"Feature count: {info['feature_count']}")
        print(f"Geometry types: {info['geometry_type']}")
        print(f"Coordinate Reference System: {info['crs']}")
        print(f"Bounds: {info['bounds']}")
        print(f"Number of attributes: {info['attribute_count']}")
        print(f"Attribute names: {', '.join(info['attribute_names'])}")

        # Print attribute statistics
        if info["attribute_stats"]:
            print("----- Attribute Statistics -----")
            for attr, stats in info["attribute_stats"].items():
                print(f"Attribute: {attr}")
                for stat_name, stat_value in stats.items():
                    print(
                        f"  {stat_name}: {stat_value:.4f}"
                        if isinstance(stat_value, float)
                        else f"  {stat_name}: {stat_value}"
                    )

        # Show a preview if requested
        if show_preview:
            gdf = _read_vector_file(vector_path)
            fig, ax = plt.subplots(figsize=figsize)
            gdf.plot(ax=ax, cmap="viridis")
            ax.set_title(f"Preview: {vector_path}")
            plt.tight_layout()
            plt.show()

            # # Show a sample of the attribute table
            # if not gdf.empty:
            #     print("\n----- Sample of attribute table (first 5 rows) -----")
            #     print(gdf.head().to_string())

    except (OSError, ValueError) as e:
        logger.error(f"Error reading vector data: {str(e)}")


# Alternative implementation using OGR directly
def get_vector_info_ogr(vector_path: str) -> Optional[Dict[str, Any]]:
    """Get basic information about a vector dataset using OGR.

    Args:
        vector_path (str): Path to the vector file

    Returns:
        dict: Dictionary containing the basic information about the vector dataset,
            or None if the file cannot be opened
    """
    from osgeo import ogr

    # Register all OGR drivers
    ogr.RegisterAll()

    # Open the dataset
    ds = ogr.Open(vector_path)
    if ds is None:
        logger.error(f"Could not open {vector_path}")
        return None

    # Basic dataset information
    info = {
        "file_path": vector_path,
        "driver": ds.GetDriver().GetName(),
        "layer_count": ds.GetLayerCount(),
        "layers": [],
    }

    # Extract information for each layer
    for i in range(ds.GetLayerCount()):
        layer = ds.GetLayer(i)
        layer_info = {
            "name": layer.GetName(),
            "feature_count": layer.GetFeatureCount(),
            "geometry_type": ogr.GeometryTypeToName(layer.GetGeomType()),
            "spatial_ref": (
                layer.GetSpatialRef().ExportToWkt() if layer.GetSpatialRef() else "None"
            ),
            "extent": layer.GetExtent(),
            "fields": [],
        }

        # Get field information
        defn = layer.GetLayerDefn()
        for j in range(defn.GetFieldCount()):
            field_defn = defn.GetFieldDefn(j)
            field_info = {
                "name": field_defn.GetName(),
                "type": field_defn.GetTypeName(),
                "width": field_defn.GetWidth(),
                "precision": field_defn.GetPrecision(),
            }
            layer_info["fields"].append(field_info)

        info["layers"].append(layer_info)

    # Close the dataset
    ds = None

    return info


def analyze_vector_attributes(
    vector_path: str, attribute_name: str
) -> Optional[Dict[str, Any]]:
    """Analyze a specific attribute in a vector dataset and create a histogram.

    Args:
        vector_path (str): Path to the vector file
        attribute_name (str): Name of the attribute to analyze

    Returns:
        dict: Dictionary containing analysis results for the attribute
    """
    try:
        gdf = gpd.read_file(vector_path)

        # Check if attribute exists
        if attribute_name not in gdf.columns:
            logger.warning(f"Attribute '{attribute_name}' not found in the dataset")
            return None

        # Get the attribute series
        attr = gdf[attribute_name]

        # Perform different analyses based on data type
        if pd.api.types.is_numeric_dtype(attr):
            # Numeric attribute
            analysis = {
                "attribute": attribute_name,
                "type": "numeric",
                "count": attr.count(),
                "null_count": attr.isna().sum(),
                "min": attr.min(),
                "max": attr.max(),
                "mean": attr.mean(),
                "median": attr.median(),
                "std": attr.std(),
                "unique_values": attr.nunique(),
            }

            # Create histogram
            plt.figure(figsize=(10, 6))
            plt.hist(attr.dropna(), bins=20, alpha=0.7, color="blue")
            plt.title(f"Histogram of {attribute_name}")
            plt.xlabel(attribute_name)
            plt.ylabel("Frequency")
            plt.grid(True, alpha=0.3)
            plt.show()

        else:
            # Categorical attribute
            analysis = {
                "attribute": attribute_name,
                "type": "categorical",
                "count": attr.count(),
                "null_count": attr.isna().sum(),
                "unique_values": attr.nunique(),
                "value_counts": attr.value_counts().to_dict(),
            }

            # Create bar plot for top categories
            top_n = min(10, attr.nunique())
            plt.figure(figsize=(10, 6))
            attr.value_counts().head(top_n).plot(kind="bar", color="skyblue")
            plt.title(f"Top {top_n} values for {attribute_name}")
            plt.xlabel(attribute_name)
            plt.ylabel("Count")
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

        return analysis

    except (OSError, ValueError, KeyError) as e:
        logger.error(f"Error analyzing attribute: {str(e)}")
        return None


def visualize_vector_by_attribute(
    vector_path: str,
    attribute_name: str,
    cmap: str = "viridis",
    figsize: Tuple[int, int] = (10, 8),
) -> bool:
    """Create a thematic map visualization of vector data based on an attribute.

    Args:
        vector_path (str): Path to the vector file
        attribute_name (str): Name of the attribute to visualize
        cmap (str, optional): Matplotlib colormap name. Defaults to 'viridis'.
        figsize (tuple, optional): Figure size as (width, height). Defaults to (10, 8).

    Returns:
        bool: True if visualization was successful, False otherwise
    """
    try:
        # Read the vector data
        gdf = gpd.read_file(vector_path)

        # Check if attribute exists
        if attribute_name not in gdf.columns:
            logger.warning(f"Attribute '{attribute_name}' not found in the dataset")
            return False

        # Create the plot
        fig, ax = plt.subplots(figsize=figsize)

        # Determine plot type based on data type
        if pd.api.types.is_numeric_dtype(gdf[attribute_name]):
            # Continuous data
            gdf.plot(column=attribute_name, cmap=cmap, legend=True, ax=ax)
        else:
            # Categorical data
            gdf.plot(column=attribute_name, categorical=True, legend=True, ax=ax)

        # Add title and labels
        ax.set_title(f"{os.path.basename(vector_path)} - {attribute_name}")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        # Add basemap or additional elements if available
        # Note: Additional options could be added here for more complex maps

        plt.tight_layout()
        plt.show()

    except (OSError, ValueError, KeyError) as e:
        logger.error(f"Error visualizing data: {str(e)}")


def export_tiles_to_geojson(
    tile_coordinates, src, output_path, tile_size=None, stride=None
) -> str:
    """
    Export tile footprints directly to GeoJSON without creating an overview image.

    Derived footprints follow the source raster's full affine transform.

    Args:
        tile_coordinates (list): A list of dictionaries containing tile information.
            A tile's supplied ``bounds`` take precedence over the source transform.
        src (rasterio.io.DatasetReader): The source raster dataset.
        output_path (str): The path where the GeoJSON will be saved.
        tile_size (int, optional): The size of each tile in pixels. Only needed if not in tile_coordinates.
        stride (int, optional): The stride between tiles in pixels. Used to calculate overlaps between tiles.

    Returns:
        str: Path to the saved GeoJSON file.
    """
    features = []

    for tile in tile_coordinates:
        # Get the size from the tile or use the provided parameter
        tile_width = tile.get("width", tile.get("size", tile_size))
        tile_height = tile.get("height", tile.get("size", tile_size))

        if tile_width is None or tile_height is None:
            raise ValueError(
                "Tile size not found in tile data and no tile_size parameter provided"
            )

        # Get bounds from the tile
        if "bounds" in tile:
            # If bounds are already in geo coordinates
            minx, miny, maxx, maxy = tile["bounds"]
            polygon = box(minx, miny, maxx, maxy)
        else:
            # Try to calculate bounds from transform if available
            if hasattr(src, "transform"):
                # Convert pixel coordinates to geo coordinates
                window_transform = src.transform
                x, y = tile["x"], tile["y"]
                if window_transform[1] == 0 and window_transform[3] == 0:
                    minx = window_transform[2] + x * window_transform[0]
                    maxy = window_transform[5] + y * window_transform[4]
                    maxx = minx + tile_width * window_transform[0]
                    miny = maxy + tile_height * window_transform[4]
                    polygon = box(minx, miny, maxx, maxy)
                else:
                    affine_transform = Affine(*window_transform[:6])
                    corners = [
                        affine_transform * (x, y),
                        affine_transform * (x + tile_width, y),
                        affine_transform * (x + tile_width, y + tile_height),
                        affine_transform * (x, y + tile_height),
                    ]
                    polygon = Polygon(corners)
            else:
                raise ValueError(
                    "Cannot determine bounds. Neither 'bounds' in tile nor transform in src."
                )

        # Calculate overlap with neighboring tiles if stride is provided
        overlap = 0
        if stride is not None and stride < tile_width:
            overlap = tile_width - stride

        # Create a GeoJSON feature
        feature = {
            "type": "Feature",
            "geometry": mapping(polygon),
            "properties": {
                "index": tile["index"],
                "has_features": tile.get("has_features", False),
                "tile_width_px": tile_width,
                "tile_height_px": tile_height,
            },
        }

        # Add overlap information if stride is provided
        if stride is not None:
            feature["properties"]["stride_px"] = stride
            feature["properties"]["overlap_px"] = overlap

        # Add additional properties from the tile
        for key, value in tile.items():
            if key not in ["bounds", "geometry"]:
                feature["properties"][key] = value

        features.append(feature)

    # Create the GeoJSON collection
    geojson_collection = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "crs": (
                src.crs.to_string() if hasattr(src.crs, "to_string") else str(src.crs)
            ),
            "total_tiles": len(features),
            "source_raster_dimensions": (
                [src.width, src.height] if hasattr(src, "width") else None
            ),
        },
    }

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    # Save to file
    with open(output_path, "w") as f:
        json.dump(geojson_collection, f)

    logger.info(f"GeoJSON saved to {output_path}")
    return output_path


def _is_mercator(crs: Any) -> bool:
    """Check for (Web) Mercator, whose scale grows with the latitude.

    Args:
        crs: The pyproj CRS to check.

    Returns:
        bool: True for Mercator and Web Mercator, False for any other CRS,
        including Transverse and Oblique Mercator.
    """
    operation = getattr(crs, "coordinate_operation", None)
    method = getattr(operation, "method_name", None) or ""
    return method.startswith("Mercator") or "Pseudo Mercator" in method


def add_geometric_properties(
    data: gpd.GeoDataFrame,
    properties: Optional[List[str]] = None,
    area_unit: str = "m2",
    length_unit: str = "m",
) -> gpd.GeoDataFrame:
    """Calculates geometric properties and adds them to the GeoDataFrame.

    This function calculates various geometric properties of features in a
    GeoDataFrame and adds them as new columns without modifying existing attributes.

    Args:
        data: GeoDataFrame containing vector features.
        properties: List of geometric properties to calculate. Options include:
            'area', 'length', 'perimeter', 'centroid_x', 'centroid_y', 'bounds',
            'convex_hull_area', 'orientation', 'complexity', 'area_bbox',
            'area_convex', 'area_filled', 'major_length', 'minor_length',
            'eccentricity', 'diameter_area', 'extent', 'solidity',
            'elongation'.
            Defaults to ['area', 'length'] if None.
        area_unit: String specifying the unit for area calculation ('m2', 'km2',
            'ha'). Defaults to 'm2'.
        length_unit: String specifying the unit for length calculation ('m', 'km').
            Defaults to 'm'.

    Area, length, axis and diameter columns are always in these metric units,
    including for projected CRSs measured in feet. Geographic and Mercator
    coordinates (such as EPSG:3857) are measured in the UTM zone of the data.
    Coordinate columns ('centroid_x', 'centroid_y', 'bounds') stay in the units
    of the input CRS.

    Returns:
        geopandas.GeoDataFrame: A copy of the input GeoDataFrame with added
        geometric property columns.
    """
    from shapely.ops import unary_union

    if isinstance(data, str):
        from .raster import read_vector

        data = read_vector(data)

    # Make a copy to avoid modifying the original
    result = data.copy()

    # Default properties to calculate
    if properties is None:
        properties = [
            "area",
            "length",
            "perimeter",
            "convex_hull_area",
            "orientation",
            "complexity",
            "area_bbox",
            "area_convex",
            "area_filled",
            "major_length",
            "minor_length",
            "eccentricity",
            "diameter_area",
            "extent",
            "solidity",
            "elongation",
        ]

    # Make sure we're working with a GeoDataFrame with a valid CRS

    if not isinstance(result, gpd.GeoDataFrame):
        raise ValueError("Input must be a GeoDataFrame")

    if result.crs is None:
        raise ValueError(
            "GeoDataFrame must have a defined coordinate reference system (CRS)"
        )

    # Ensure we're working with a projected CRS for accurate measurements
    original_crs = result.crs
    was_reprojected = False
    no_shapes = (result.geometry.isna() | result.geometry.is_empty).all()
    # Coordinate columns stay in the input CRS, so they need no UTM zone, which
    # does not exist for data near the poles
    needs_measuring = bool(set(properties) - {"centroid_x", "centroid_y", "bounds"})
    if result.crs.is_geographic or (
        _is_mercator(result.crs) and needs_measuring and not no_shapes
    ):
        # Reproject to a suitable projected CRS for accurate measurements
        result = result.to_crs(result.estimate_utm_crs())
        was_reprojected = True

    # Projected coordinates may use linear units other than metres.
    axis_info = getattr(result.crs, "axis_info", None) or ()
    linear_unit_factor = 1.0
    if axis_info:
        linear_unit_factor = (
            getattr(axis_info[0], "unit_conversion_factor", None) or 1.0
        )
    convert_linear_units = linear_unit_factor != 1.0
    area_unit_factor = linear_unit_factor**2

    # Basic area calculation with unit conversion
    if "area" in properties:
        # Calculate area (only for polygons)
        area = result.geometry.apply(
            lambda geom: geom.area if isinstance(geom, (Polygon, MultiPolygon)) else 0
        )
        if convert_linear_units:
            area = area.astype(float) * area_unit_factor

        # Convert to requested units
        if area_unit == "km2":
            area = area / 1_000_000  # m² to km²
            unit_suffix = "km2"
        elif area_unit == "ha":
            area = area / 10_000  # m² to hectares
            unit_suffix = "ha"
        else:  # Default is m²
            unit_suffix = "m2"
        result[f"area_{unit_suffix}"] = area

    # Length calculation with unit conversion
    if "length" in properties:
        # Calculate length (works for lines and polygon boundaries)
        length = result.geometry.length
        if convert_linear_units:
            length = length * linear_unit_factor

        # Convert to requested units
        if length_unit == "km":
            length = length / 1_000  # m to km
            unit_suffix = "km"
        else:  # Default is m
            unit_suffix = "m"
        result[f"length_{unit_suffix}"] = length

    # Perimeter calculation (for polygons)
    if "perimeter" in properties:
        perimeter = result.geometry.apply(
            lambda geom: (
                geom.boundary.length if isinstance(geom, (Polygon, MultiPolygon)) else 0
            )
        )
        if convert_linear_units:
            perimeter = perimeter.astype(float) * linear_unit_factor

        # Convert to requested units
        if length_unit == "km":
            perimeter = perimeter / 1_000  # m to km
            unit_suffix = "km"
        else:  # Default is m
            unit_suffix = "m"
        result[f"perimeter_{unit_suffix}"] = perimeter

    # Precompute projected centroids while in projected CRS (avoids geographic
    # centroid distortion and warnings), then transform back to original_crs.
    projected_centroids = None
    if original_crs.is_geographic and (
        "centroid_x" in properties or "centroid_y" in properties
    ):
        projected_centroids = result.geometry.centroid

    # Area of bounding box
    if "area_bbox" in properties:
        bounds = result.geometry.bounds
        bbox_area = (bounds.maxx - bounds.minx) * (bounds.maxy - bounds.miny)
        if convert_linear_units:
            bbox_area = bbox_area * area_unit_factor

        # Convert to requested units
        if area_unit == "km2":
            bbox_area = bbox_area / 1_000_000
            unit_suffix = "km2"
        elif area_unit == "ha":
            bbox_area = bbox_area / 10_000
            unit_suffix = "ha"
        else:  # Default is m²
            unit_suffix = "m2"
        result[f"area_bbox_{unit_suffix}"] = bbox_area

    # Area of convex hull
    if "area_convex" in properties or "convex_hull_area" in properties:
        convex_area = result.geometry.convex_hull.area
        if convert_linear_units:
            convex_area = convex_area * area_unit_factor

        # Convert to requested units
        if area_unit == "km2":
            convex_area = convex_area / 1_000_000
            unit_suffix = "km2"
        elif area_unit == "ha":
            convex_area = convex_area / 10_000
            unit_suffix = "ha"
        else:  # Default is m2
            unit_suffix = "m2"

        if "area_convex" in properties:
            result[f"area_convex_{unit_suffix}"] = convex_area
        if "convex_hull_area" in properties:
            result[f"convex_hull_area_{unit_suffix}"] = convex_area

    # Area of filled geometry (no holes)
    if "area_filled" in properties:

        def get_filled_area(geom):
            if not isinstance(geom, (Polygon, MultiPolygon)):
                return 0

            if isinstance(geom, MultiPolygon):
                # For MultiPolygon, fill all constituent polygons
                filled_polys = [Polygon(p.exterior) for p in geom.geoms]
                return unary_union(filled_polys).area
            else:
                # For single Polygon, create a new one with just the exterior ring
                return Polygon(geom.exterior).area

        filled_area = result.geometry.apply(get_filled_area)
        if convert_linear_units:
            filled_area = filled_area.astype(float) * area_unit_factor

        # Convert to requested units
        if area_unit == "km2":
            filled_area = filled_area / 1_000_000
            unit_suffix = "km2"
        elif area_unit == "ha":
            filled_area = filled_area / 10_000
            unit_suffix = "ha"
        else:  # Default is m²
            unit_suffix = "m2"
        result[f"area_filled_{unit_suffix}"] = filled_area

    # Axes lengths, eccentricity, orientation, and elongation
    if any(
        p in properties
        for p in [
            "major_length",
            "minor_length",
            "eccentricity",
            "orientation",
            "elongation",
        ]
    ):

        def get_axes_properties(geom):
            # Skip non-polygons
            if not isinstance(geom, (Polygon, MultiPolygon)):
                return None, None, None, None, None

            # Handle multipolygons by using the largest polygon
            if isinstance(geom, MultiPolygon):
                # Get the polygon with the largest area
                geom = sorted(list(geom.geoms), key=lambda p: p.area, reverse=True)[0]

            try:
                # Get the minimum rotated rectangle
                rect = geom.minimum_rotated_rectangle

                # Degenerate/collinear polygons can yield a LineString or Point
                if not isinstance(rect, Polygon):
                    return None, None, None, None, None

                # Extract coordinates
                coords = list(rect.exterior.coords)[
                    :-1
                ]  # Remove the duplicated last point

                if len(coords) < 4:
                    return None, None, None, None, None

                # Two adjacent sides give both dimensions of the rectangle
                sides = []
                for p1, p2 in zip(coords[:2], coords[1:3]):
                    dx = p2[0] - p1[0]
                    dy = p2[1] - p1[1]
                    length = np.sqrt(dx**2 + dy**2)
                    angle = np.degrees(np.arctan2(dy, dx)) % 180
                    sides.append((length, angle))

                # The longer side is the major axis and sets the orientation
                (major_length, orientation), (minor_length, _) = sorted(
                    sides, reverse=True
                )

                # Calculate eccentricity
                if major_length > 0:
                    # Eccentricity for an ellipse: e = sqrt(1 - (b²/a²))
                    # where a is the semi-major axis and b is the semi-minor axis
                    eccentricity = np.sqrt(
                        1 - ((minor_length / 2) ** 2 / (major_length / 2) ** 2)
                    )
                else:
                    eccentricity = 0

                # Calculate elongation (ratio of major to minor axis)
                elongation = major_length / minor_length if minor_length > 0 else 1

                return major_length, minor_length, eccentricity, orientation, elongation

            except (ValueError, TypeError, ZeroDivisionError) as e:
                # For debugging
                # print(f"Error calculating axes: {e}")
                return None, None, None, None, None

        # Apply the function and split the results
        axes_data = result.geometry.apply(get_axes_properties)

        if "major_length" in properties:
            major_length = axes_data.apply(lambda x: x[0] if x else None)
            if convert_linear_units:
                major_length = major_length.astype(float) * linear_unit_factor
            # Convert to requested units
            if length_unit == "km":
                major_length = major_length / 1_000
                unit_suffix = "km"
            else:
                unit_suffix = "m"
            result[f"major_length_{unit_suffix}"] = major_length

        if "minor_length" in properties:
            minor_length = axes_data.apply(lambda x: x[1] if x else None)
            if convert_linear_units:
                minor_length = minor_length.astype(float) * linear_unit_factor
            # Convert to requested units
            if length_unit == "km":
                minor_length = minor_length / 1_000
                unit_suffix = "km"
            else:
                unit_suffix = "m"
            result[f"minor_length_{unit_suffix}"] = minor_length

        if "eccentricity" in properties:
            result["eccentricity"] = axes_data.apply(lambda x: x[2] if x else None)

        if "orientation" in properties:
            result["orientation"] = axes_data.apply(lambda x: x[3] if x else None)

        if "elongation" in properties:
            result["elongation"] = axes_data.apply(lambda x: x[4] if x else None)

    # Equivalent diameter based on area
    if "diameter_area" in properties:

        def get_equivalent_diameter(geom):
            if not isinstance(geom, (Polygon, MultiPolygon)) or geom.area <= 0:
                return None
            # Diameter of a circle with the same area: d = 2 * sqrt(A / π)
            return 2 * np.sqrt(geom.area / np.pi)

        diameter_area = result.geometry.apply(get_equivalent_diameter)
        if convert_linear_units:
            diameter_area = diameter_area.astype(float) * linear_unit_factor

        # Convert to requested units
        if length_unit == "km":
            diameter_area = diameter_area / 1_000
            unit_suffix = "km"
        else:
            unit_suffix = "m"
        result[f"equivalent_diameter_area_{unit_suffix}"] = diameter_area

    # Extent (ratio of shape area to bounding box area)
    if "extent" in properties:

        def get_extent(geom):
            if not isinstance(geom, (Polygon, MultiPolygon)) or geom.area <= 0:
                return None

            bounds = geom.bounds
            bbox_area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])

            if bbox_area > 0:
                return geom.area / bbox_area
            return None

        result["extent"] = result.geometry.apply(get_extent)

    # Solidity (ratio of shape area to convex hull area)
    if "solidity" in properties:

        def get_solidity(geom):
            if not isinstance(geom, (Polygon, MultiPolygon)) or geom.area <= 0:
                return None

            convex_hull_area = geom.convex_hull.area

            if convex_hull_area > 0:
                return geom.area / convex_hull_area
            return None

        result["solidity"] = result.geometry.apply(get_solidity)

    # Complexity (ratio of perimeter to area)
    if "complexity" in properties:

        def calc_complexity(geom):
            if isinstance(geom, (Polygon, MultiPolygon)) and geom.area > 0:
                # Shape index: P / (2 * sqrt(π * A))
                # Normalized to 1 for a circle, higher for more complex shapes
                return geom.boundary.length / (2 * np.sqrt(np.pi * geom.area))
            return None

        result["complexity"] = result.geometry.apply(calc_complexity)

    if was_reprojected:
        # Restore the input geometry instead of transforming it back
        result = result.set_geometry(data.geometry)

    # Compute coordinate-valued properties in the returned (original) CRS
    if "centroid_x" in properties or "centroid_y" in properties:
        centroids = (
            projected_centroids.to_crs(original_crs)
            if projected_centroids is not None
            else result.geometry.centroid
        )
        if "centroid_x" in properties:
            result["centroid_x"] = centroids.x
        if "centroid_y" in properties:
            result["centroid_y"] = centroids.y

    if "bounds" in properties:
        bounds = result.geometry.bounds
        result["minx"] = bounds.minx
        result["miny"] = bounds.miny
        result["maxx"] = bounds.maxx
        result["maxy"] = bounds.maxy

    return result


def vector_to_geojson(
    filename: str, output: Optional[str] = None, **kwargs: Any
) -> Optional[Union[Dict, str]]:
    """Converts a vector file to a geojson file.

    Args:
        filename (str): The vector file path.
        output (str, optional): The output geojson file path. Defaults to None.

    Returns:
        dict: The geojson dictionary.
    """

    if filename.startswith("http"):
        filename = download_file(filename)

    gdf = gpd.read_file(filename, **kwargs)
    if output is None:
        return gdf.__geo_interface__
    else:
        gdf.to_file(output, driver="GeoJSON")


def geojson_to_coords(
    geojson: str, src_crs: str = "epsg:4326", dst_crs: str = "epsg:4326"
) -> List[List[float]]:
    """Converts a geojson file or a dictionary of feature collection to a list of centroid coordinates.

    Args:
        geojson (str | dict): The geojson file path or a dictionary of feature collection.
        src_crs (str, optional): The source CRS. Defaults to "epsg:4326".
        dst_crs (str, optional): The destination CRS. Defaults to "epsg:4326".

    Returns:
        list: A list of centroid coordinates in the format of [[x1, y1], [x2, y2], ...]
    """

    import io
    import json
    import warnings
    from rasterio.warp import transform as transform_coords

    if isinstance(geojson, dict):
        source = io.StringIO(json.dumps(geojson))
    elif isinstance(geojson, str) and geojson.lstrip().startswith("{"):
        source = io.StringIO(geojson)
    else:
        source = geojson
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdf = gpd.read_file(source, driver="GeoJSON")
        valid_geoms = gdf.geometry[gdf.geometry.notna() & ~gdf.geometry.is_empty]
        centroids = valid_geoms.centroid
    centroid_list = [
        [point.x, point.y]
        for point in centroids
        if point is not None and not point.is_empty
    ]
    if src_crs != dst_crs and centroid_list:
        xs, ys = transform_coords(
            src_crs,
            dst_crs,
            [x[0] for x in centroid_list],
            [x[1] for x in centroid_list],
        )
        centroid_list = [[x, y] for x, y in zip(xs, ys)]
    return centroid_list


def boxes_to_vector(
    coords: Union[List[List[float]], np.ndarray],
    src_crs: str,
    dst_crs: str = "EPSG:4326",
    output: Optional[str] = None,
    **kwargs: Any,
) -> Optional[gpd.GeoDataFrame]:
    """
    Convert a list of bounding box coordinates to vector data.

    Args:
        coords (list): A list of bounding box coordinates in the format [[left, top, right, bottom], [left, top, right, bottom], ...].
        src_crs (int or str): The EPSG code or proj4 string representing the source coordinate reference system (CRS) of the input coordinates.
        dst_crs (int or str, optional): The EPSG code or proj4 string representing the destination CRS to reproject the data (default is "EPSG:4326").
        output (str or None, optional): The full file path (including the directory and filename without the extension) where the vector data should be saved.
                                       If None (default), the function returns the GeoDataFrame without saving it to a file.
        **kwargs: Additional keyword arguments to pass to geopandas.GeoDataFrame.to_file() when saving the vector data.

    Returns:
        geopandas.GeoDataFrame or None: The GeoDataFrame with the converted vector data if output is None, otherwise None if the data is saved to a file.
    """

    from shapely.geometry import box

    # Create a list of Shapely Polygon objects based on the provided coordinates
    polygons = [box(*coord) for coord in coords]

    # Create a GeoDataFrame with the Shapely Polygon objects
    gdf = gpd.GeoDataFrame({"geometry": polygons}, crs=src_crs)

    # Reproject the GeoDataFrame to the specified EPSG code
    gdf_reprojected = gdf.to_crs(dst_crs)

    if output is not None:
        gdf_reprojected.to_file(output, **kwargs)
    else:
        return gdf_reprojected


def geojson_to_xy(
    src_fp: str, geojson: str, coord_crs: str = "epsg:4326", **kwargs: Any
) -> List[List[float]]:
    """Converts a geojson file or a dictionary of feature collection to a list of pixel coordinates.

    Args:
        src_fp: The source raster file path.
        geojson: The geojson file path or a dictionary of feature collection.
        coord_crs: The coordinate CRS of the input coordinates. Defaults to "epsg:4326".
        **kwargs: Additional keyword arguments to pass to rasterio.transform.rowcol.

    Returns:
        A list of pixel coordinates in the format of [[x1, y1], [x2, y2], ...]
    """
    with rasterio.open(src_fp) as src:
        src_crs = src.crs
    coords = geojson_to_coords(geojson, coord_crs, src_crs)
    return coords_to_xy(src_fp, coords, src_crs, **kwargs)


def smooth_vector(
    vector_data: Union[str, gpd.GeoDataFrame],
    output_path: str = None,
    segment_length: float = None,
    smooth_iterations: int = 3,
    num_cores: int = 0,
    merge_collection: bool = True,
    merge_field: str = None,
    merge_multipolygons: bool = True,
    preserve_area: bool = True,
    area_tolerance: float = 0.01,
    **kwargs: Any,
) -> gpd.GeoDataFrame:
    """Smooth a vector data using the smoothify library.
        See https://github.com/DPIRD-DMA/Smoothify for more details.

    Args:
        vector_data: The vector data to smooth.
        output_path: The path to save the smoothed vector data. If None, returns the smoothed vector data.
        segment_length: Resolution of the original raster data in map units. If None (default), automatically
            detects by finding the minimum segment length (from a data sample). Recommended to specify explicitly when known.
        smooth_iterations: The number of iterations to smooth the vector data.
        num_cores: Number of cores to use for parallel processing. If 0 (default), uses all available cores.
        merge_collection: Whether to merge/dissolve adjacent geometries in collections before smoothing.
        merge_field: Column name to use for dissolving geometries. Only valid when merge_collection=True.
            If None, dissolves all geometries together. If specified, dissolves geometries grouped by the column values.
        merge_multipolygons: Whether to merge adjacent polygons within MultiPolygons before smoothing
        preserve_area: Whether to restore original area after smoothing via buffering (applies to Polygons only)
        area_tolerance: Percentage of original area allowed as error (e.g., 0.01 = 0.01% error = 99.99% preservation).
            Only affects Polygons when preserve_area=True

    Returns:
        gpd.GeoDataFrame: The smoothed vector data.

    Examples:
        >>> import geoai
        >>> gdf = geoai.read_vector("path/to/vector.geojson")
        >>> smoothed_gdf = geoai.smooth_vector(gdf, smooth_iterations=3, output_path="path/to/smoothed_vector.geojson")
        >>> smoothed_gdf.head()
        >>> smoothed_gdf.explore()
    """
    try:
        from smoothify import smoothify
    except ImportError as exc:
        raise ImportError(
            "The 'smoothify' package is required for smooth_vector(). "
            "Install it with: pip install smoothify"
        ) from exc

    if isinstance(vector_data, str):
        vector_data = leafmap.read_vector(vector_data)

    smoothed_vector_data = smoothify(
        geom=vector_data,
        segment_length=segment_length,
        smooth_iterations=smooth_iterations,
        num_cores=num_cores,
        merge_collection=merge_collection,
        merge_field=merge_field,
        merge_multipolygons=merge_multipolygons,
        preserve_area=preserve_area,
        area_tolerance=area_tolerance,
        **kwargs,
    )
    if output_path is not None:
        smoothed_vector_data.to_file(output_path)
    return smoothed_vector_data


def _recover_geopackage(path: str) -> None:
    """Finish pending SQLite recovery so *path* can be copied or replaced safely.

    SQLite applies a leftover ``-wal`` or hot ``-journal`` file to whichever
    database sits beside it, so one left by an earlier writer would undo a
    replacement. Opening the database merges or rolls back those changes and
    removes the file, unless another connection still has the database open.

    Args:
        path: GeoPackage path, which may not exist.

    Raises:
        RuntimeError: If pending changes cannot be recovered, or another
            connection still has the GeoPackage open.
    """
    import sqlite3
    from contextlib import closing

    # SQLite keeps these files beside the database itself, not beside a symlink
    path = os.path.realpath(path)

    def _pending() -> List[str]:
        """Return the sidecar files SQLite would still act on."""
        found = [path + "-wal"] if os.path.exists(path + "-wal") else []
        try:
            with open(path + "-journal", "rb") as journal:
                # SQLite ignores a journal that is empty or has a zeroed header
                if journal.read(1) not in (b"", b"\0"):
                    found.append(path + "-journal")
        except FileNotFoundError:
            pass
        return found

    pending = _pending()
    if not pending:
        return
    if not os.path.exists(path):
        raise RuntimeError(
            f"Cannot write {path}: found {', '.join(pending)} without its "
            "GeoPackage. Restore the GeoPackage or remove the leftover file first."
        )
    try:
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"Cannot write {path}: recovering its pending changes failed ({exc})."
        ) from exc
    pending = _pending()
    if pending:
        raise RuntimeError(
            f"Cannot write {path}: {', '.join(pending)} is still in use. Close "
            "other programs or connections using the GeoPackage and try again."
        )


def write_vector(
    gdf: gpd.GeoDataFrame,
    output_path: Union[str, os.PathLike],
    driver: Optional[str] = None,
    overwrite: bool = True,
    **kwargs: Any,
) -> str:
    """Write a GeoDataFrame to a cloud-native or standard geospatial vector format.

    Dispatches automatically by file extension when ``driver`` is ``None``:

    - ``.parquet`` / ``.pq`` / ``.geoparquet``: GeoParquet via ``gdf.to_parquet``
      (atomic write via temporary file and ``os.replace``).
    - ``.fgb``: FlatGeobuf (atomic write).
    - ``.gpkg``: GeoPackage (atomic write).
    - ``.geojson`` / ``.json``: GeoJSON (atomic write).
    - ``.shp``: ESRI Shapefile.

    Missing parent directories are created automatically.

    Pass ``mode="a"`` to append to an existing non-Parquet file. Except for
    shapefiles, each append copies the whole file first so that a failed write
    leaves the original intact; combine many small batches before writing.
    Close other connections to an existing GeoPackage before writing to it.
    Changes left in a ``-wal`` or ``-journal`` file by an earlier writer are
    recovered first.

    Replacing an existing file keeps its permissions.

    Args:
        gdf: Input ``geopandas.GeoDataFrame`` to write.
        output_path: Destination vector file path.
        driver: Optional explicit driver name (e.g. ``"GPKG"``, ``"GeoJSON"``,
            ``"FlatGeobuf"``, ``"ESRI Shapefile"``, or ``"Parquet"``). When
            ``None``, inferred from the file extension.
        overwrite: If ``False`` and ``output_path`` already exists, raises
            ``FileExistsError``, even when appending. Defaults to ``True``.
        **kwargs: Additional keyword arguments forwarded to ``gdf.to_parquet``
            or ``gdf.to_file``.

    Returns:
        str: Path to the written vector file.

    Raises:
        TypeError: If ``gdf`` is not a ``geopandas.GeoDataFrame``.
        FileExistsError: If ``overwrite`` is ``False`` and the file exists.
        ValueError: If the extension is unsupported and no ``driver`` is given.
        RuntimeError: If an existing GeoPackage is still open elsewhere, or its
            pending changes cannot be recovered.
    """
    import shutil
    import stat
    import tempfile

    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError(f"Expected a geopandas.GeoDataFrame, got {type(gdf).__name__}")

    out_path = os.fspath(output_path)
    if not overwrite and os.path.exists(out_path):
        raise FileExistsError(f"Output file already exists: {out_path}")

    parent_dir = os.path.dirname(os.path.abspath(out_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    ext = os.path.splitext(out_path)[1].lower()
    ext_to_driver = {
        ".fgb": "FlatGeobuf",
        ".gpkg": "GPKG",
        ".geojson": "GeoJSON",
        ".json": "GeoJSON",
        ".shp": "ESRI Shapefile",
    }
    parquet_exts = {".parquet", ".pq", ".geoparquet"}

    use_parquet = (
        driver is not None and driver.lower() in {"parquet", "geoparquet"}
    ) or (driver is None and ext in parquet_exts)

    resolved_driver = driver if driver is not None else ext_to_driver.get(ext)
    if resolved_driver is None and not use_parquet:
        supported = sorted(list(parquet_exts) + list(ext_to_driver.keys()))
        raise ValueError(
            f"Unsupported vector file extension {ext!r}. "
            f"Supported extensions: {supported}, or pass an explicit driver."
        )

    # Shapefiles write multiple sidecar files (.dbf, .shx, .prj), so write directly
    if not use_parquet and (
        resolved_driver.lower() == "esri shapefile" or ext == ".shp"
    ):
        gdf.to_file(out_path, driver=resolved_driver, **kwargs)
        return out_path

    if not use_parquet and resolved_driver.lower() == "gpkg":
        _recover_geopackage(out_path)

    # Single-file formats can be written atomically inside a sibling temp
    # directory using the target basename so drivers like GPKG preserve the
    # expected default layer name. New files get the usual default permissions.
    tmp_dir = tempfile.mkdtemp(dir=parent_dir, prefix=".geoai_vec_")
    tmp_path = os.path.join(tmp_dir, os.path.basename(out_path))
    try:
        if use_parquet:
            gdf.to_parquet(tmp_path, **kwargs)
        else:
            # Append to a copy so the existing features survive the atomic replace.
            append = kwargs.get("mode") == "a" or kwargs.get("append", False)
            if append and os.path.isfile(out_path):
                shutil.copyfile(out_path, tmp_path)
            gdf.to_file(tmp_path, driver=resolved_driver, **kwargs)
        if os.name != "nt" and os.path.isfile(out_path):
            os.chmod(tmp_path, stat.S_IMODE(os.stat(out_path).st_mode))
        os.replace(tmp_path, out_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out_path
