#!/usr/bin/env python

"""Tests for batch-wide class ID consistency in `export_geotiff_tiles_batch`.

Regression coverage for issue #920: class IDs used to be derived from each
image/mask pair in isolation, so a mask missing one of the classes shifted the
pixel values and annotation category IDs of every remaining class.
"""

import json
import os
import tempfile
import unittest
import unittest.mock

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from geoai.utils.training import (
    _build_class_to_id,
    _collect_batch_class_mapping,
    _validate_class_to_id,
    export_geotiff_tiles,
    export_geotiff_tiles_batch,
    export_training_data,
)

TILE = 64
CRS = "EPSG:32617"


def _write_image(folder, name, x0, y0):
    """Write a small 3-band RGB GeoTIFF.

    Args:
        folder: Directory to write the image into.
        name: Base filename without extension.
        x0: Left coordinate of the raster.
        y0: Top coordinate of the raster.

    Returns:
        str: Path to the written GeoTIFF.
    """
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=TILE,
        width=TILE,
        count=3,
        dtype="uint8",
        crs=CRS,
        transform=from_origin(x0, y0, 1, 1),
    ) as dst:
        dst.write(np.full((3, TILE, TILE), 128, dtype=np.uint8))
    return path


def _class_boxes(x0, y0, count):
    """Build one small non-overlapping box per class.

    Args:
        x0: Left coordinate of the parent raster.
        y0: Top coordinate of the parent raster.
        count: Number of boxes to create.

    Returns:
        list: Shapely polygons inside the raster footprint.
    """
    return [
        box(x0 + 4 + i * 16, y0 - 20, x0 + 4 + i * 16 + 10, y0 - 4)
        for i in range(count)
    ]


def _write_vector(folder, name, x0, y0, classes, field="name"):
    """Write a GeoJSON mask with one labelled box per class.

    Args:
        folder: Directory to write the vector into.
        name: Base filename without extension.
        x0: Left coordinate of the parent raster.
        y0: Top coordinate of the parent raster.
        classes: Sequence of class values.
        field: Name of the class value field.

    Returns:
        str: Path to the written GeoJSON file.
    """
    os.makedirs(folder, exist_ok=True)
    gdf = gpd.GeoDataFrame(
        {field: list(classes), "geometry": _class_boxes(x0, y0, len(classes))},
        crs=CRS,
    )
    path = os.path.join(folder, f"{name}.geojson")
    gdf.to_file(path, driver="GeoJSON")
    return path


def _write_raster_mask(folder, name, x0, y0, class_values):
    """Write a single-band raster mask containing the given class values.

    Args:
        folder: Directory to write the mask into.
        name: Base filename without extension.
        x0: Left coordinate of the raster.
        y0: Top coordinate of the raster.
        class_values: Sequence of pixel values to burn in.

    Returns:
        str: Path to the written GeoTIFF.
    """
    os.makedirs(folder, exist_ok=True)
    data = np.zeros((TILE, TILE), dtype=np.uint8)
    for i, value in enumerate(class_values):
        col = 4 + i * 16
        data[4:20, col : col + 10] = value
    path = os.path.join(folder, f"{name}.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=TILE,
        width=TILE,
        count=1,
        dtype="uint8",
        crs=CRS,
        transform=from_origin(x0, y0, 1, 1),
    ) as dst:
        dst.write(data, 1)
    return path


def _mask_values(output_folder):
    """Collect the unique non-zero pixel values of every exported mask tile.

    Args:
        output_folder: Batch export output folder.

    Returns:
        dict: Mapping of mask filename to a sorted list of class IDs.
    """
    masks_dir = os.path.join(output_folder, "masks")
    values = {}
    for filename in sorted(os.listdir(masks_dir)):
        with rasterio.open(os.path.join(masks_dir, filename)) as src:
            unique = np.unique(src.read(1))
        values[filename] = [int(v) for v in unique if v != 0]
    return values


class TestCollectBatchClassMapping(unittest.TestCase):
    """Unit tests for the batch-wide class scanner."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def test_union_of_vector_classes_is_sorted(self):
        a = _write_vector(self.root, "a", 0, 100, ["car", "truck", "bus"])
        b = _write_vector(self.root, "b", 200, 100, ["truck", "bus"])

        mapping, unclassified = _collect_batch_class_mapping([a, b], "name", quiet=True)

        self.assertEqual(mapping, {"bus": 1, "car": 2, "truck": 3})
        self.assertEqual(unclassified, 1)

    def test_mapping_is_order_independent(self):
        a = _write_vector(self.root, "a", 0, 100, ["car", "truck", "bus"])
        b = _write_vector(self.root, "b", 200, 100, ["truck", "bus"])

        self.assertEqual(
            _collect_batch_class_mapping([a, b], "name", quiet=True),
            _collect_batch_class_mapping([b, a], "name", quiet=True),
        )

    def test_rare_raster_class_is_not_missed(self):
        # A class covering a handful of pixels in a large raster is invisible to
        # a decimated read but must still get an ID (issue #920 follow-up).
        path = os.path.join(self.root, "rare.tif")
        data = np.zeros((2048, 2048), dtype=np.uint8)
        data[:1024, :] = 1
        data[2040:2043, 2040:2043] = 2
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=2048,
            width=2048,
            count=1,
            dtype="uint8",
            crs=CRS,
            transform=from_origin(0, 2048, 1, 1),
        ) as dst:
            dst.write(data, 1)

        mapping, _ = _collect_batch_class_mapping([path], quiet=True)

        self.assertEqual(mapping, {1: 1, 2: 2})

    def test_masks_without_class_field_get_their_own_id(self):
        # ID 1 belongs to a real class, so field-less features must not silently
        # be merged into it.
        labelled = _write_vector(self.root, "a", 0, 100, ["car", "bus"])
        unlabelled = _write_vector(self.root, "b", 200, 100, ["x"], field="other")

        mapping, unclassified = _collect_batch_class_mapping(
            [labelled, unlabelled], "name", quiet=True
        )

        self.assertEqual(mapping["bus"], 1)
        self.assertEqual(mapping["car"], 2)
        self.assertEqual(unclassified, 3)
        self.assertEqual(mapping["unclassified"], 3)

    def test_null_class_values_get_the_unclassified_id(self):
        # The column exists but some rows are null, so those features must not
        # land on whichever real class sorts to ID 1.
        gdf = gpd.GeoDataFrame(
            {"name": ["car", None, "bus"], "geometry": _class_boxes(0, 100, 3)},
            crs=CRS,
        )
        path = os.path.join(self.root, "nulls.geojson")
        gdf.to_file(path, driver="GeoJSON")

        mapping, unclassified = _collect_batch_class_mapping([path], "name", quiet=True)

        self.assertEqual(mapping["bus"], 1)
        self.assertEqual(mapping["car"], 2)
        self.assertEqual(unclassified, 3)
        self.assertEqual(mapping["unclassified"], 3)

    def test_unclassified_name_avoids_collision(self):
        path = _write_vector(self.root, "a", 0, 100, ["unclassified", "car"])
        unlabelled = _write_vector(self.root, "b", 200, 100, ["x"], field="other")

        mapping, unclassified = _collect_batch_class_mapping(
            [path, unlabelled], "name", quiet=True
        )

        self.assertEqual(mapping["unclassified"], 2)
        self.assertEqual(mapping["unclassified_"], unclassified)

    def test_raster_masks_use_union_of_pixel_values(self):
        a = _write_raster_mask(self.root, "a", 0, 100, [7, 8, 9])
        b = _write_raster_mask(self.root, "b", 200, 100, [8, 9])

        mapping, _ = _collect_batch_class_mapping([a, b], quiet=True)

        self.assertEqual(mapping, {7: 1, 8: 2, 9: 3})

    def test_missing_class_field_falls_back_to_single_class(self):
        path = _write_vector(self.root, "a", 0, 100, ["car"], field="label")

        mapping, unclassified = _collect_batch_class_mapping([path], "name", quiet=True)

        self.assertEqual(mapping, {1: 1})
        self.assertEqual(unclassified, 1)

    def test_missing_field_everywhere_warns(self):
        # A typo in class_value_field should not fail silently.
        path = _write_vector(self.root, "a", 0, 100, ["car"], field="label")

        with self.assertLogs("geoai", level="WARNING") as captured:
            mapping, unclassified = _collect_batch_class_mapping(
                [path], "name", quiet=False
            )

        self.assertEqual(mapping, {1: 1})
        self.assertEqual(unclassified, 1)
        self.assertTrue(any("not found in 1 mask file" in m for m in captured.output))

    def test_preloaded_geodataframe_is_reused(self):
        path = _write_vector(self.root, "a", 0, 100, ["car", "bus"])
        gdf = gpd.read_file(path)

        with unittest.mock.patch(
            "geopandas.read_file", side_effect=AssertionError("should not re-read")
        ):
            mapping, _ = _collect_batch_class_mapping(
                [path], "name", quiet=True, preloaded={path: gdf}
            )

        self.assertEqual(mapping, {"bus": 1, "car": 2})

    def test_too_many_classes_for_uint8_warns(self):
        # Mask tiles are uint8, so more than 255 class IDs cannot be stored.
        classes = [f"c{i:04d}" for i in range(300)]
        gdf = gpd.GeoDataFrame(
            {"name": classes, "geometry": _class_boxes(0, 100, len(classes))},
            crs=CRS,
        )
        path = os.path.join(self.root, "many.geojson")
        gdf.to_file(path, driver="GeoJSON")

        with self.assertWarns(UserWarning) as captured:
            mapping, _ = _collect_batch_class_mapping([path], "name", quiet=True)

        self.assertEqual(len(mapping), 300)
        self.assertIn("uint8", str(captured.warning))

    def test_unreadable_masks_are_skipped(self):
        good = _write_vector(self.root, "good", 0, 100, ["car"])
        missing = os.path.join(self.root, "missing.geojson")

        mapping, _ = _collect_batch_class_mapping(
            [good, missing, None], "name", quiet=True
        )

        self.assertEqual(mapping, {"car": 1})

    def test_mixed_raster_and_vector_masks_are_still_mapped(self):
        # Raster masks contribute int class values and vector masks contribute
        # strings, which are not sortable against each other.
        vector = _write_vector(self.root, "a", 0, 100, ["car", "bus"])
        raster = _write_raster_mask(self.root, "b", 200, 100, [7, 8])

        mapping, _ = _collect_batch_class_mapping([vector, raster], "name", quiet=True)

        self.assertEqual(set(mapping.keys()), {"car", "bus", 7, 8})
        self.assertEqual(sorted(mapping.values()), [1, 2, 3, 4])


class TestExportGeotiffTilesBatchClassIds(unittest.TestCase):
    """End-to-end class consistency checks across the batch export modes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        self.images = os.path.join(self.root, "images")
        self.output = os.path.join(self.root, "tiles")

    def _read_coco(self):
        with open(os.path.join(self.output, "annotations", "instances.json")) as fh:
            return json.load(fh)

    def test_vector_folder_masks_share_class_ids(self):
        vectors = os.path.join(self.root, "vectors")
        _write_image(self.images, "a", 0, 1000)
        _write_vector(vectors, "a", 0, 1000, ["car", "truck", "bus"])
        _write_image(self.images, "b", 1000, 1000)
        _write_vector(vectors, "b", 1000, 1000, ["truck", "bus"])

        export_geotiff_tiles_batch(
            images_folder=self.images,
            masks_folder=vectors,
            output_folder=self.output,
            match_by_name=True,
            class_value_field="name",
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            metadata_format="COCO",
            quiet=True,
        )

        coco = self._read_coco()
        categories = {c["id"]: c["name"] for c in coco["categories"]}
        self.assertEqual(categories, {1: "bus", 2: "car", 3: "truck"})

        values = _mask_values(self.output)
        self.assertEqual(len(values), 2)
        by_base = {name.split("_")[0]: ids for name, ids in values.items()}
        # "car" (ID 2) only exists in mask A, but bus/truck keep IDs 1 and 3.
        self.assertEqual(by_base["a"], [1, 2, 3])
        self.assertEqual(by_base["b"], [1, 3])

    def test_coco_annotations_use_the_batch_categories(self):
        vectors = os.path.join(self.root, "vectors")
        _write_image(self.images, "a", 0, 1000)
        _write_vector(vectors, "a", 0, 1000, ["car", "truck", "bus"])
        _write_image(self.images, "b", 1000, 1000)
        _write_vector(vectors, "b", 1000, 1000, ["truck", "bus"])

        export_geotiff_tiles_batch(
            images_folder=self.images,
            masks_folder=vectors,
            output_folder=self.output,
            match_by_name=True,
            class_value_field="name",
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            metadata_format="COCO",
            quiet=True,
        )

        coco = self._read_coco()
        categories = {c["id"]: c["name"] for c in coco["categories"]}
        file_names = {img["id"]: img["file_name"] for img in coco["images"]}
        per_tile = {}
        for ann in coco["annotations"]:
            per_tile.setdefault(file_names[ann["image_id"]], set()).add(
                categories[ann["category_id"]]
            )

        named = {name.split("_")[0]: sorted(v) for name, v in per_tile.items()}
        self.assertEqual(named["a"], ["bus", "car", "truck"])
        self.assertEqual(named["b"], ["bus", "truck"])

    def test_raster_folder_masks_share_class_ids(self):
        masks = os.path.join(self.root, "masks")
        _write_image(self.images, "a", 0, 1000)
        _write_raster_mask(masks, "a", 0, 1000, [7, 8, 9])
        _write_image(self.images, "b", 1000, 1000)
        _write_raster_mask(masks, "b", 1000, 1000, [8, 9])

        export_geotiff_tiles_batch(
            images_folder=self.images,
            masks_folder=masks,
            output_folder=self.output,
            match_by_name=True,
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            metadata_format="COCO",
            quiet=True,
        )

        by_base = {
            name.split("_")[0]: ids for name, ids in _mask_values(self.output).items()
        }
        self.assertEqual(by_base["a"], [1, 2, 3])
        self.assertEqual(by_base["b"], [2, 3])

    def test_single_vector_file_shares_class_ids(self):
        _write_image(self.images, "a", 0, 1000)
        _write_image(self.images, "b", 1000, 1000)
        gdf = gpd.GeoDataFrame(
            {
                "name": ["car", "truck", "bus", "truck", "bus"],
                "geometry": _class_boxes(0, 1000, 3) + _class_boxes(1000, 1000, 2),
            },
            crs=CRS,
        )
        masks_file = os.path.join(self.root, "all.geojson")
        gdf.to_file(masks_file, driver="GeoJSON")

        export_geotiff_tiles_batch(
            images_folder=self.images,
            masks_file=masks_file,
            output_folder=self.output,
            class_value_field="name",
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            metadata_format="COCO",
            quiet=True,
        )

        by_base = {
            name.split("_")[0]: ids for name, ids in _mask_values(self.output).items()
        }
        self.assertEqual(by_base["a"], [1, 2, 3])
        self.assertEqual(by_base["b"], [1, 3])

    def test_yolo_class_indices_match_classes_file(self):
        vectors = os.path.join(self.root, "vectors")
        _write_image(self.images, "a", 0, 1000)
        _write_vector(vectors, "a", 0, 1000, ["car", "truck", "bus"])
        _write_image(self.images, "b", 1000, 1000)
        _write_vector(vectors, "b", 1000, 1000, ["truck", "bus"])

        export_geotiff_tiles_batch(
            images_folder=self.images,
            masks_folder=vectors,
            output_folder=self.output,
            match_by_name=True,
            class_value_field="name",
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            metadata_format="YOLO",
            quiet=True,
        )

        labels_dir = os.path.join(self.output, "labels")
        with open(os.path.join(labels_dir, "classes.txt")) as fh:
            classes = [line.strip() for line in fh if line.strip()]
        self.assertEqual(classes, ["bus", "car", "truck"])

        found = {}
        for filename in sorted(os.listdir(labels_dir)):
            if filename == "classes.txt" or not filename.endswith(".txt"):
                continue
            with open(os.path.join(labels_dir, filename)) as fh:
                indices = {int(line.split()[0]) for line in fh if line.strip()}
            found[filename.split("_")[0]] = sorted(classes[i] for i in indices)

        self.assertEqual(found["a"], ["bus", "car", "truck"])
        self.assertEqual(found["b"], ["bus", "truck"])

    def test_unlabelled_mask_does_not_borrow_a_real_class_id(self):
        vectors = os.path.join(self.root, "vectors")
        _write_image(self.images, "a", 0, 1000)
        _write_vector(vectors, "a", 0, 1000, ["car", "bus"])
        _write_image(self.images, "b", 1000, 1000)
        _write_vector(vectors, "b", 1000, 1000, ["x"], field="other")

        export_geotiff_tiles_batch(
            images_folder=self.images,
            masks_folder=vectors,
            output_folder=self.output,
            match_by_name=True,
            class_value_field="name",
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            metadata_format="COCO",
            quiet=True,
        )

        categories = {c["id"]: c["name"] for c in self._read_coco()["categories"]}
        self.assertEqual(categories, {1: "bus", 2: "car", 3: "unclassified"})

        by_base = {
            name.split("_")[0]: ids for name, ids in _mask_values(self.output).items()
        }
        self.assertEqual(by_base["a"], [1, 2])
        # The unlabelled mask gets its own ID instead of colliding with "bus".
        self.assertEqual(by_base["b"], [3])

    def test_null_class_values_do_not_borrow_a_real_class_id(self):
        vectors = os.path.join(self.root, "vectors")
        _write_image(self.images, "a", 0, 1000)
        os.makedirs(vectors, exist_ok=True)
        gdf = gpd.GeoDataFrame(
            {"name": ["car", None, "bus"], "geometry": _class_boxes(0, 1000, 3)},
            crs=CRS,
        )
        gdf.to_file(os.path.join(vectors, "a.geojson"), driver="GeoJSON")

        export_geotiff_tiles_batch(
            images_folder=self.images,
            masks_folder=vectors,
            output_folder=self.output,
            match_by_name=True,
            class_value_field="name",
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            metadata_format="COCO",
            quiet=True,
        )

        categories = {c["id"]: c["name"] for c in self._read_coco()["categories"]}
        self.assertEqual(categories, {1: "bus", 2: "car", 3: "unclassified"})
        # bus, car and the null feature each keep a distinct ID.
        self.assertEqual(list(_mask_values(self.output).values())[0], [1, 2, 3])

    def test_mixed_raster_and_vector_masks_share_one_id_space(self):
        # A masks folder may legally hold both kinds. The raster remap compares
        # its integer pixels against every mapping key, including the string
        # keys contributed by the vector masks, so check they stay disjoint.
        masks = os.path.join(self.root, "masks")
        _write_image(self.images, "a", 0, 1000)
        _write_vector(masks, "a", 0, 1000, ["car", "bus"])
        _write_image(self.images, "b", 1000, 1000)
        _write_raster_mask(masks, "b", 1000, 1000, [7, 8])

        export_geotiff_tiles_batch(
            images_folder=self.images,
            masks_folder=masks,
            output_folder=self.output,
            match_by_name=True,
            class_value_field="name",
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            metadata_format="COCO",
            quiet=True,
        )

        categories = {c["id"]: c["name"] for c in self._read_coco()["categories"]}
        self.assertEqual(categories, {1: "7", 2: "8", 3: "bus", 4: "car"})

        by_base = {
            name.split("_")[0]: ids for name, ids in _mask_values(self.output).items()
        }
        self.assertEqual(by_base["b"], [1, 2])
        self.assertEqual(by_base["a"], [3, 4])

    def test_images_only_mode_is_unaffected(self):
        _write_image(self.images, "a", 0, 1000)

        stats = export_geotiff_tiles_batch(
            images_folder=self.images,
            output_folder=self.output,
            tile_size=TILE,
            stride=TILE,
            quiet=True,
        )

        self.assertEqual(stats["total_tiles"], 1)
        self.assertFalse(os.path.exists(os.path.join(self.output, "masks")))


class TestPreserveAndExplicitClassMapping(unittest.TestCase):
    """Regression coverage for issue #1181: keep class IDs stable when a class
    is absent from a scene, year, or batch via ``remap_classes=False`` or an
    explicit ``class_to_id`` mapping.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def _read_single_mask(self, path):
        with rasterio.open(path) as src:
            unique = np.unique(src.read(1))
        return [int(v) for v in unique if v != 0]

    def test_validate_class_to_id_rejects_invalid_inputs(self):
        for bad in (
            {},
            [1, 2],
            {1: -1},
            {1: 256},
            {1: True},
            {1: "a"},
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                _validate_class_to_id(bad)

        # Background-only mappings (e.g. returned when remap_classes=False sees
        # only class 0) are accepted so exported stats can always be reused.
        self.assertEqual(_validate_class_to_id({0: 0}), {0: 0})

        normalized = _validate_class_to_id(
            {
                np.int64(0): np.int64(0),
                np.int64(1): np.int64(1),
                np.int64(4): np.int64(4),
            }
        )
        self.assertEqual(normalized, {0: 0, 1: 1, 4: 4})
        self.assertTrue(
            all(type(k) is int and type(v) is int for k, v in normalized.items())
        )

    def test_build_class_to_id_preserve_validation(self):
        self.assertEqual(
            _build_class_to_id([1, 2, 4], remap_classes=False), {1: 1, 2: 2, 4: 4}
        )
        self.assertEqual(
            _build_class_to_id([0.0, 1.0, 4.0], remap_classes=False), {0: 0, 1: 1, 4: 4}
        )
        for bad in (["car"], [1.5], [True], [-1], [256], [float("nan")]):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                _build_class_to_id(bad, remap_classes=False)

    def test_batch_raster_remap_false_keeps_original_ids_across_years(self):
        # Year A has classes 1, 2, 3, 4; Year B is missing class 3 (only 1, 2, 4).
        # Exporting each year separately with remap_classes=False must keep 4 as 4.
        img_a = os.path.join(self.root, "year_a_imgs")
        msk_a = os.path.join(self.root, "year_a_msks")
        out_a = os.path.join(self.root, "year_a_out")
        _write_image(img_a, "y2020", 0, 1000)
        _write_raster_mask(msk_a, "y2020", 0, 1000, [1, 2, 3])
        # Put class 4 in a separate patch inside the 64x64 tile
        with rasterio.open(os.path.join(msk_a, "y2020.tif"), "r+") as ds:
            arr = ds.read(1)
            arr[30:45, 4:14] = 4
            ds.write(arr, 1)

        img_b = os.path.join(self.root, "year_b_imgs")
        msk_b = os.path.join(self.root, "year_b_msks")
        out_b = os.path.join(self.root, "year_b_out")
        _write_image(img_b, "y2021", 0, 1000)
        _write_raster_mask(msk_b, "y2021", 0, 1000, [1, 2, 4])

        stats_a = export_geotiff_tiles_batch(
            images_folder=img_a,
            masks_folder=msk_a,
            output_folder=out_a,
            match_by_name=True,
            tile_size=TILE,
            stride=TILE,
            metadata_format="COCO",
            remap_classes=False,
            quiet=True,
        )
        stats_b = export_geotiff_tiles_batch(
            images_folder=img_b,
            masks_folder=msk_b,
            output_folder=out_b,
            match_by_name=True,
            tile_size=TILE,
            stride=TILE,
            metadata_format="COCO",
            remap_classes=False,
            quiet=True,
        )

        self.assertEqual(stats_a["class_to_id"], {1: 1, 2: 2, 3: 3, 4: 4})
        self.assertEqual(stats_b["class_to_id"], {1: 1, 2: 2, 4: 4})
        self.assertEqual(list(_mask_values(out_a).values())[0], [1, 2, 3, 4])
        self.assertEqual(list(_mask_values(out_b).values())[0], [1, 2, 4])

        with open(os.path.join(out_b, "annotations", "instances.json")) as fh:
            coco_b = json.load(fh)
        self.assertEqual(
            {c["id"]: c["name"] for c in coco_b["categories"]},
            {1: "1", 2: "2", 4: "4"},
        )
        self.assertEqual(
            sorted(a["category_id"] for a in coco_b["annotations"]),
            [1, 2, 4],
        )

    def test_batch_vector_remap_false_and_yolo_alignment(self):
        imgs = os.path.join(self.root, "vec_imgs")
        vecs = os.path.join(self.root, "vec_msks")
        out = os.path.join(self.root, "vec_out")
        _write_image(imgs, "y2021", 0, 1000)
        _write_vector(vecs, "y2021", 0, 1000, [1, 2, 4], field="class")

        export_geotiff_tiles_batch(
            images_folder=imgs,
            masks_folder=vecs,
            output_folder=out,
            match_by_name=True,
            class_value_field="class",
            tile_size=TILE,
            stride=TILE,
            metadata_format="YOLO",
            remap_classes=False,
            quiet=True,
        )

        self.assertEqual(list(_mask_values(out).values())[0], [1, 2, 4])

        labels_dir = os.path.join(out, "labels")
        with open(os.path.join(labels_dir, "classes.txt")) as fh:
            classes = [line.strip() for line in fh if line.strip()]
        self.assertEqual(classes, ["1", "2", "class_3", "4"])

        lbl_files = [
            f
            for f in os.listdir(labels_dir)
            if f.endswith(".txt") and f != "classes.txt"
        ]
        self.assertEqual(len(lbl_files), 1)
        with open(os.path.join(labels_dir, lbl_files[0])) as fh:
            indices = sorted(int(line.split()[0]) for line in fh if line.strip())
        self.assertEqual(indices, [0, 1, 3])
        self.assertEqual([classes[i] for i in indices], ["1", "2", "4"])

    def test_batch_remap_false_null_values_do_not_collide_with_sparse_ids(self):
        gdf = gpd.GeoDataFrame(
            {"class": [1, None, 4], "geometry": _class_boxes(0, 100, 3)},
            crs=CRS,
        )
        path = os.path.join(self.root, "sparse_nulls.geojson")
        gdf.to_file(path, driver="GeoJSON")

        mapping, unclassified = _collect_batch_class_mapping(
            [path], "class", quiet=True, remap_classes=False
        )

        self.assertEqual(mapping[1], 1)
        self.assertEqual(mapping[4], 4)
        self.assertEqual(unclassified, 5)
        self.assertEqual(mapping["unclassified"], 5)

        # When class 255 is already present, pick the lowest free ID in 1..255
        # instead of 256 (which would wrap to 0 when written as uint8).
        gdf_255 = gpd.GeoDataFrame(
            {"class": [1, None, 255], "geometry": _class_boxes(0, 100, 3)},
            crs=CRS,
        )
        path_255 = os.path.join(self.root, "sparse_nulls_255.geojson")
        gdf_255.to_file(path_255, driver="GeoJSON")

        mapping_255, unclassified_255 = _collect_batch_class_mapping(
            [path_255], "class", quiet=True, remap_classes=False
        )
        self.assertEqual(mapping_255[1], 1)
        self.assertEqual(mapping_255[255], 255)
        self.assertEqual(unclassified_255, 2)
        self.assertEqual(mapping_255["unclassified"], 2)

    def test_batch_explicit_class_to_id_across_separate_calls(self):
        # Reuse stats_a["class_to_id"] for a separate batch missing a string class.
        img_a = os.path.join(self.root, "str_a_imgs")
        vec_a = os.path.join(self.root, "str_a_vecs")
        out_a = os.path.join(self.root, "str_a_out")
        _write_image(img_a, "y2020", 0, 1000)
        _write_vector(vec_a, "y2020", 0, 1000, ["crop", "forest", "water"], field="lc")

        img_b = os.path.join(self.root, "str_b_imgs")
        vec_b = os.path.join(self.root, "str_b_vecs")
        out_b = os.path.join(self.root, "str_b_out")
        _write_image(img_b, "y2021", 0, 1000)
        _write_vector(vec_b, "y2021", 0, 1000, ["crop", "water"], field="lc")

        stats_a = export_geotiff_tiles_batch(
            images_folder=img_a,
            masks_folder=vec_a,
            output_folder=out_a,
            match_by_name=True,
            class_value_field="lc",
            tile_size=TILE,
            stride=TILE,
            metadata_format="COCO",
            quiet=True,
        )
        stats_b = export_geotiff_tiles_batch(
            images_folder=img_b,
            masks_folder=vec_b,
            output_folder=out_b,
            match_by_name=True,
            class_value_field="lc",
            tile_size=TILE,
            stride=TILE,
            metadata_format="COCO",
            class_to_id=stats_a["class_to_id"],
            quiet=True,
        )

        self.assertEqual(stats_a["class_to_id"], {"crop": 1, "forest": 2, "water": 3})
        self.assertEqual(stats_b["class_to_id"], stats_a["class_to_id"])
        # "water" keeps ID 3 in Year B even though "forest" (ID 2) is absent.
        self.assertEqual(list(_mask_values(out_b).values())[0], [1, 3])
        with open(os.path.join(out_b, "annotations", "instances.json")) as fh:
            coco_b = json.load(fh)
        self.assertEqual(
            {c["id"]: c["name"] for c in coco_b["categories"]},
            {1: "crop", 2: "forest", 3: "water"},
        )
        self.assertEqual(
            sorted(a["category_id"] for a in coco_b["annotations"]),
            [1, 3],
        )

    def test_batch_explicit_class_to_id_merges_and_ignores_unmapped(self):
        imgs = os.path.join(self.root, "merge_imgs")
        msks = os.path.join(self.root, "merge_msks")
        out = os.path.join(self.root, "merge_out")
        _write_image(imgs, "a", 0, 1000)
        _write_raster_mask(msks, "a", 0, 1000, [11, 12, 99])

        export_geotiff_tiles_batch(
            images_folder=imgs,
            masks_folder=msks,
            output_folder=out,
            match_by_name=True,
            tile_size=TILE,
            stride=TILE,
            metadata_format="COCO",
            class_to_id={0: 0, 11: 1, 12: 1, 41: 2},
            quiet=True,
        )

        # 11 and 12 both map to 1; 99 is unmapped and becomes 0 (background).
        self.assertEqual(list(_mask_values(out).values())[0], [1])
        with open(os.path.join(out, "annotations", "instances.json")) as fh:
            coco = json.load(fh)
        cat_ids = [c["id"] for c in coco["categories"]]
        self.assertEqual(cat_ids, [1, 2])

    def test_batch_explicit_class_to_id_unmapped_vector_becomes_background(self):
        imgs = os.path.join(self.root, "filt_imgs")
        vecs = os.path.join(self.root, "filt_vecs")
        out = os.path.join(self.root, "filt_out")
        _write_image(imgs, "a", 0, 1000)
        _write_vector(vecs, "a", 0, 1000, [1, 2, 99], field="class")

        export_geotiff_tiles_batch(
            images_folder=imgs,
            masks_folder=vecs,
            output_folder=out,
            match_by_name=True,
            class_value_field="class",
            tile_size=TILE,
            stride=TILE,
            metadata_format="COCO",
            class_to_id={1: 1, 2: 2},
            quiet=True,
        )

        self.assertEqual(list(_mask_values(out).values())[0], [1, 2])
        with open(os.path.join(out, "annotations", "instances.json")) as fh:
            coco = json.load(fh)
        self.assertEqual(
            sorted(a["category_id"] for a in coco["annotations"]),
            [1, 2],
        )

    def test_export_geotiff_tiles_single_raster_and_vector_preserve_and_explicit(self):
        img = _write_image(self.root, "single_img", 0, 1000)
        msk_raster = _write_raster_mask(self.root, "single_msk", 0, 1000, [1, 2, 4])
        out_r = os.path.join(self.root, "single_out_r")

        stats_r = export_geotiff_tiles(
            in_raster=img,
            out_folder=out_r,
            in_class_data=msk_raster,
            tile_size=TILE,
            stride=TILE,
            remap_classes=False,
            quiet=True,
        )
        self.assertEqual(stats_r["class_to_id"], {1: 1, 2: 2, 4: 4})
        self.assertEqual(
            self._read_single_mask(os.path.join(out_r, "labels", "tile_000000.tif")),
            [1, 2, 4],
        )

        # Vector with explicit class_to_id omitting an unmapped class + YOLO
        msk_vec = _write_vector(
            self.root, "single_vec", 0, 1000, ["crop", "water", "ignore"], field="lc"
        )
        out_v = os.path.join(self.root, "single_out_v")
        stats_v = export_geotiff_tiles(
            in_raster=img,
            out_folder=out_v,
            in_class_data=msk_vec,
            tile_size=TILE,
            stride=TILE,
            class_value_field="lc",
            metadata_format="YOLO",
            class_to_id={"crop": 1, "forest": 2, "water": 3},
            quiet=True,
        )
        self.assertEqual(stats_v["class_to_id"], {"crop": 1, "forest": 2, "water": 3})
        self.assertEqual(
            self._read_single_mask(os.path.join(out_v, "labels", "tile_000000.tif")),
            [1, 3],
        )
        with open(os.path.join(out_v, "classes.txt")) as fh:
            self.assertEqual(
                [line.strip() for line in fh if line.strip()],
                ["crop", "forest", "water"],
            )
        with open(os.path.join(out_v, "labels", "tile_000000.txt")) as fh:
            yolo_ids = sorted(int(line.split()[0]) for line in fh if line.strip())
        self.assertEqual(yolo_ids, [0, 2])

    def test_export_training_data_preserve_and_explicit_class_to_id(self):
        img = _write_image(self.root, "td_img", 0, 1000)
        vec = _write_vector(self.root, "td_vec", 0, 1000, [1, 2, 4], field="class")

        out_preserve = os.path.join(self.root, "td_preserve")
        stats_p, _ = export_training_data(
            in_raster=img,
            out_folder=out_preserve,
            in_class_data=vec,
            tile_size_x=TILE,
            tile_size_y=TILE,
            stride_x=TILE,
            stride_y=TILE,
            metadata_format="COCO",
            class_value_field="class",
            remap_classes=False,
            quiet=True,
        )
        self.assertEqual(stats_p["class_to_id"], {1: 1, 2: 2, 4: 4})
        self.assertEqual(
            self._read_single_mask(
                os.path.join(out_preserve, "labels", "tile_000000.tif")
            ),
            [1, 2, 4],
        )
        with open(os.path.join(out_preserve, "annotations", "instances.json")) as fh:
            coco_p = json.load(fh)
        self.assertEqual(
            {c["id"]: c["name"] for c in coco_p["categories"]},
            {1: "1", 2: "2", 4: "4"},
        )
        self.assertEqual(
            sorted(a["category_id"] for a in coco_p["annotations"]),
            [1, 2, 4],
        )

        # Explicit class_to_id that includes absent class 3 and filters out class 4
        out_explicit = os.path.join(self.root, "td_explicit")
        stats_e, _ = export_training_data(
            in_raster=img,
            out_folder=out_explicit,
            in_class_data=vec,
            tile_size_x=TILE,
            tile_size_y=TILE,
            stride_x=TILE,
            stride_y=TILE,
            metadata_format="COCO",
            class_value_field="class",
            class_to_id={0: 0, 1: 1, 2: 2, 3: 3},
            quiet=True,
        )
        self.assertEqual(stats_e["class_to_id"], {0: 0, 1: 1, 2: 2, 3: 3})
        self.assertEqual(
            self._read_single_mask(
                os.path.join(out_explicit, "labels", "tile_000000.tif")
            ),
            [1, 2],
        )
        with open(os.path.join(out_explicit, "annotations", "instances.json")) as fh:
            coco_e = json.load(fh)
        self.assertEqual(
            {c["id"]: c["name"] for c in coco_e["categories"]},
            {1: "1", 2: "2", 3: "3"},
        )
        self.assertEqual(
            sorted(a["category_id"] for a in coco_e["annotations"]),
            [1, 2],
        )

    def test_export_geotiff_tiles_flipnslide_rejects_class_mapping_options(self):
        img = _write_image(self.root, "fns_img", 0, 1000)
        msk = _write_raster_mask(self.root, "fns_msk", 0, 1000, [1, 2, 4])

        with self.assertRaises(ValueError):
            export_geotiff_tiles(
                in_raster=img,
                out_folder=os.path.join(self.root, "fns_out_1"),
                in_class_data=msk,
                tile_size=TILE,
                tiling_strategy="flipnslide",
                remap_classes=False,
                quiet=True,
            )

        with self.assertRaises(ValueError):
            export_geotiff_tiles(
                in_raster=img,
                out_folder=os.path.join(self.root, "fns_out_2"),
                in_class_data=msk,
                tile_size=TILE,
                tiling_strategy="flipnslide",
                class_to_id={1: 1, 2: 2, 4: 4},
                quiet=True,
            )

    def test_float_raster_fractional_rejected_and_integer_accepted_when_remap_false(
        self,
    ):
        img = _write_image(self.root, "flt_img", 0, 1000)

        frac_path = os.path.join(self.root, "frac_msk.tif")
        frac_arr = np.zeros((TILE, TILE), dtype=np.float32)
        frac_arr[4:20, 4:20] = 1.5
        with rasterio.open(
            frac_path,
            "w",
            driver="GTiff",
            height=TILE,
            width=TILE,
            count=1,
            dtype="float32",
            crs=CRS,
            transform=from_origin(0, 1000, 1, 1),
        ) as dst:
            dst.write(frac_arr, 1)

        with self.assertRaises(ValueError):
            export_geotiff_tiles(
                in_raster=img,
                out_folder=os.path.join(self.root, "frac_out"),
                in_class_data=frac_path,
                tile_size=TILE,
                stride=TILE,
                remap_classes=False,
                quiet=True,
            )
        with self.assertRaises(ValueError):
            _collect_batch_class_mapping([frac_path], quiet=True, remap_classes=False)

        int_flt_path = os.path.join(self.root, "int_flt_msk.tif")
        int_flt_arr = np.zeros((TILE, TILE), dtype=np.float32)
        int_flt_arr[4:20, 4:14] = 1.0
        int_flt_arr[4:20, 20:30] = 4.0
        with rasterio.open(
            int_flt_path,
            "w",
            driver="GTiff",
            height=TILE,
            width=TILE,
            count=1,
            dtype="float32",
            crs=CRS,
            transform=from_origin(0, 1000, 1, 1),
        ) as dst:
            dst.write(int_flt_arr, 1)

        out_ok = os.path.join(self.root, "int_flt_out")
        stats = export_geotiff_tiles(
            in_raster=img,
            out_folder=out_ok,
            in_class_data=int_flt_path,
            tile_size=TILE,
            stride=TILE,
            remap_classes=False,
            quiet=True,
        )
        self.assertEqual(stats["class_to_id"], {1: 1, 4: 4})
        self.assertEqual(
            self._read_single_mask(os.path.join(out_ok, "labels", "tile_000000.tif")),
            [1, 4],
        )

    def test_pascal_voc_uses_canonical_name_for_merged_classes(self):
        import xml.etree.ElementTree as ET

        img = _write_image(self.root, "voc_img", 0, 1000)
        vec = _write_vector(
            self.root, "voc_vec", 0, 1000, ["car", "truck", "bus"], field="cls"
        )
        merged_map = {"car": 1, "truck": 1, "bus": 2}

        out_tiles = os.path.join(self.root, "voc_tiles")
        export_geotiff_tiles(
            in_raster=img,
            out_folder=out_tiles,
            in_class_data=vec,
            tile_size=TILE,
            stride=TILE,
            class_value_field="cls",
            metadata_format="PASCAL_VOC",
            class_to_id=merged_map,
            quiet=True,
        )
        tree_tiles = ET.parse(os.path.join(out_tiles, "annotations", "tile_000000.xml"))
        names_tiles = sorted(el.text for el in tree_tiles.findall("./object/name"))
        self.assertEqual(names_tiles, ["bus", "car", "car"])

        out_td = os.path.join(self.root, "voc_td")
        export_training_data(
            in_raster=img,
            out_folder=out_td,
            in_class_data=vec,
            tile_size_x=TILE,
            tile_size_y=TILE,
            stride_x=TILE,
            stride_y=TILE,
            class_value_field="cls",
            metadata_format="PASCAL_VOC",
            class_to_id=merged_map,
            quiet=True,
        )
        tree_td = ET.parse(os.path.join(out_td, "annotations", "tile_000000.xml"))
        names_td = sorted(el.text for el in tree_td.findall("./object/name"))
        self.assertEqual(names_td, ["bus", "car", "car"])

    def test_batch_reuses_unclassified_id_from_previous_stats(self):
        img_a = os.path.join(self.root, "uncl_a_imgs")
        vec_a = os.path.join(self.root, "uncl_a_vecs")
        out_a = os.path.join(self.root, "uncl_a_out")
        _write_image(img_a, "y2020", 0, 1000)
        os.makedirs(vec_a, exist_ok=True)
        gdf_a = gpd.GeoDataFrame(
            {"class": [1, None, 4], "geometry": _class_boxes(0, 1000, 3)},
            crs=CRS,
        )
        gdf_a.to_file(os.path.join(vec_a, "y2020.geojson"), driver="GeoJSON")

        stats_a = export_geotiff_tiles_batch(
            images_folder=img_a,
            masks_folder=vec_a,
            output_folder=out_a,
            match_by_name=True,
            class_value_field="class",
            tile_size=TILE,
            stride=TILE,
            remap_classes=False,
            quiet=True,
        )
        self.assertEqual(stats_a["unclassified_id"], 5)
        self.assertEqual(list(_mask_values(out_a).values())[0], [1, 4, 5])

        # Reusing both class_to_id and unclassified_id preserves null features.
        out_b = os.path.join(self.root, "uncl_b_out")
        stats_b = export_geotiff_tiles_batch(
            images_folder=img_a,
            masks_folder=vec_a,
            output_folder=out_b,
            match_by_name=True,
            class_value_field="class",
            tile_size=TILE,
            stride=TILE,
            class_to_id=stats_a["class_to_id"],
            unclassified_id=stats_a["unclassified_id"],
            quiet=True,
        )
        self.assertEqual(stats_b["unclassified_id"], 5)
        self.assertEqual(list(_mask_values(out_b).values())[0], [1, 4, 5])

        # Invalid unclassified_id is rejected.
        with self.assertRaises(ValueError):
            export_geotiff_tiles_batch(
                images_folder=img_a,
                masks_folder=vec_a,
                output_folder=os.path.join(self.root, "uncl_bad"),
                class_to_id=stats_a["class_to_id"],
                unclassified_id=256,
                quiet=True,
            )

    def test_export_training_data_coco_registers_negative_chip_and_centers_positive(
        self,
    ):
        # 128x64 raster so CENTERED_ON_FEATURE can distinguish left vs right half.
        img_path = os.path.join(self.root, "wide_img.tif")
        with rasterio.open(
            img_path,
            "w",
            driver="GTiff",
            height=TILE,
            width=TILE * 2,
            count=3,
            dtype="uint8",
            crs=CRS,
            transform=from_origin(0, 1000, 1, 1),
        ) as dst:
            dst.write(np.full((3, TILE, TILE * 2), 128, dtype=np.uint8))

        # Left half has only omitted class 99; right half has mapped class 1.
        gdf = gpd.GeoDataFrame(
            {
                "class": [99, 1],
                "geometry": [
                    box(10, 960, 20, 970),
                    box(TILE + 20, 960, TILE + 30, 970),
                ],
            },
            crs=CRS,
        )
        vec_path = os.path.join(self.root, "wide_vec.geojson")
        gdf.to_file(vec_path, driver="GeoJSON")

        # Grid mode with output_nofeature_tiles=True: left chip is background-only
        # after filtering class 99, yet must still be registered in COCO images.
        out_grid = os.path.join(self.root, "wide_grid")
        export_training_data(
            in_raster=img_path,
            out_folder=out_grid,
            in_class_data=vec_path,
            tile_size_x=TILE,
            tile_size_y=TILE,
            stride_x=TILE,
            stride_y=TILE,
            output_nofeature_tiles=True,
            metadata_format="COCO",
            class_value_field="class",
            class_to_id={1: 1},
            quiet=True,
        )
        with open(os.path.join(out_grid, "annotations", "instances.json")) as fh:
            coco_grid = json.load(fh)
        self.assertEqual(len(coco_grid["images"]), 2)
        self.assertEqual(len(coco_grid["annotations"]), 1)

        # CENTERED_ON_FEATURE must center on positive class 1, not omitted class 99.
        out_centered = os.path.join(self.root, "wide_centered")
        export_training_data(
            in_raster=img_path,
            out_folder=out_centered,
            in_class_data=vec_path,
            tile_size_x=TILE,
            tile_size_y=TILE,
            stride_x=TILE,
            stride_y=TILE,
            crop_mode="CENTERED_ON_FEATURE",
            metadata_format="COCO",
            class_value_field="class",
            class_to_id={1: 1},
            quiet=True,
        )
        # First chip (grid x=0) must have been shifted onto class 1 and contain class 1.
        self.assertEqual(
            self._read_single_mask(
                os.path.join(out_centered, "labels", "tile_000000.tif")
            ),
            [1],
        )

    def test_explicit_positive_unclassified_id_added_to_coco_and_yolo(self):
        imgs = os.path.join(self.root, "pos_uncl_imgs")
        vecs = os.path.join(self.root, "pos_uncl_vecs")
        out_coco = os.path.join(self.root, "pos_uncl_coco")
        out_yolo = os.path.join(self.root, "pos_uncl_yolo")
        _write_image(imgs, "a", 0, 1000)
        _write_vector(vecs, "a", 0, 1000, ["car", "unknown"], field="cls")

        export_geotiff_tiles_batch(
            images_folder=imgs,
            masks_folder=vecs,
            output_folder=out_coco,
            match_by_name=True,
            class_value_field="cls",
            tile_size=TILE,
            stride=TILE,
            metadata_format="COCO",
            class_to_id={"car": 1},
            unclassified_id=5,
            quiet=True,
        )
        with open(os.path.join(out_coco, "annotations", "instances.json")) as fh:
            coco = json.load(fh)
        self.assertEqual(
            {c["id"]: c["name"] for c in coco["categories"]},
            {1: "car", 5: "unclassified"},
        )
        self.assertEqual(sorted(a["category_id"] for a in coco["annotations"]), [1, 5])

        export_geotiff_tiles_batch(
            images_folder=imgs,
            masks_folder=vecs,
            output_folder=out_yolo,
            match_by_name=True,
            class_value_field="cls",
            tile_size=TILE,
            stride=TILE,
            metadata_format="YOLO",
            class_to_id={"car": 1},
            unclassified_id=5,
            quiet=True,
        )
        with open(os.path.join(out_yolo, "labels", "classes.txt")) as fh:
            classes = [line.strip() for line in fh if line.strip()]
        self.assertEqual(len(classes), 5)
        self.assertEqual(classes[0], "car")
        self.assertEqual(classes[4], "unclassified")

    def test_missing_class_field_keeps_object_name_in_voc_and_255_exhausted_raises(
        self,
    ):
        import xml.etree.ElementTree as ET

        img = _write_image(self.root, "nofield_img", 0, 1000)
        vec = _write_vector(self.root, "nofield_vec", 0, 1000, ["x"], field="other")
        out_voc = os.path.join(self.root, "nofield_voc")

        export_geotiff_tiles(
            in_raster=img,
            out_folder=out_voc,
            in_class_data=vec,
            tile_size=TILE,
            stride=TILE,
            class_value_field="missing",
            metadata_format="PASCAL_VOC",
            quiet=True,
        )
        tree = ET.parse(os.path.join(out_voc, "annotations", "tile_000000.xml"))
        self.assertEqual([el.text for el in tree.findall("./object/name")], ["object"])

        # All 255 uint8 IDs occupied + null feature raises instead of wrapping to 256.
        all_255 = list(range(1, 256)) + [None]
        gdf_full = gpd.GeoDataFrame(
            {"class": all_255, "geometry": _class_boxes(0, 100, len(all_255))},
            crs=CRS,
        )
        path_full = os.path.join(self.root, "full_255_null.geojson")
        gdf_full.to_file(path_full, driver="GeoJSON")
        with self.assertRaises(ValueError):
            _collect_batch_class_mapping(
                [path_full], "class", quiet=True, remap_classes=False
            )

        # Explicit unclassified_id=0 works even when all 255 IDs are occupied.
        mapping_bg, uncl_bg = _collect_batch_class_mapping(
            [path_full],
            "class",
            quiet=True,
            remap_classes=False,
            unclassified_id=0,
        )
        self.assertEqual(uncl_bg, 0)
        self.assertEqual(len(mapping_bg), 255)

    def test_single_export_reuses_unclassified_id_and_sub1_float_raster_is_empty(
        self,
    ):
        img = _write_image(self.root, "sub1_img", 0, 1000)

        # Single-export missing class field: reusing class_to_id + unclassified_id
        # preserves the default class 1 instead of dropping all features.
        vec = _write_vector(self.root, "sub1_vec", 0, 1000, ["x"], field="other")
        out_first = os.path.join(self.root, "sub1_first")
        stats_first = export_geotiff_tiles(
            in_raster=img,
            out_folder=out_first,
            in_class_data=vec,
            tile_size=TILE,
            stride=TILE,
            class_value_field="missing",
            quiet=True,
        )
        self.assertEqual(stats_first["unclassified_id"], 1)
        out_second = os.path.join(self.root, "sub1_second")
        export_geotiff_tiles(
            in_raster=img,
            out_folder=out_second,
            in_class_data=vec,
            tile_size=TILE,
            stride=TILE,
            class_value_field="missing",
            class_to_id=stats_first["class_to_id"],
            unclassified_id=stats_first["unclassified_id"],
            quiet=True,
        )
        self.assertEqual(
            self._read_single_mask(
                os.path.join(out_second, "labels", "tile_000000.tif")
            ),
            [1],
        )

        # Float32 raster with only 0.5 produces an empty mapping under remap_classes=True
        # and must be treated as background (skipped when skip_empty_tiles=True).
        sub1_path = os.path.join(self.root, "sub1_msk.tif")
        arr = np.full((TILE, TILE), 0.5, dtype=np.float32)
        with rasterio.open(
            sub1_path,
            "w",
            driver="GTiff",
            height=TILE,
            width=TILE,
            count=1,
            dtype="float32",
            crs=CRS,
            transform=from_origin(0, 1000, 1, 1),
        ) as dst:
            dst.write(arr, 1)

        out_sub1 = os.path.join(self.root, "sub1_out")
        stats_sub1 = export_geotiff_tiles(
            in_raster=img,
            out_folder=out_sub1,
            in_class_data=sub1_path,
            tile_size=TILE,
            stride=TILE,
            skip_empty_tiles=True,
            quiet=True,
        )
        self.assertEqual(stats_sub1["total_tiles"], 0)
        self.assertEqual(stats_sub1["tiles_with_features"], 0)


if __name__ == "__main__":
    unittest.main()
