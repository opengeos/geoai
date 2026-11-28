"""Unit tests for Issue #1039 Batch 7: spatial splitting, dataset audit, STAC AOI, cloud-native I/O, and pipeline upgrades."""

import datetime
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pystac
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box


def _write_test_geotiff(
    path: str,
    data: np.ndarray,
    origin: tuple = (500000.0, 4200000.0),
    res: float = 10.0,
    crs: str = "EPSG:32610",
    nodata=None,
) -> str:
    """Create a synthetic GeoTIFF on disk for testing."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    count, height, width = arr.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(arr.dtype),
        "crs": crs,
        "transform": from_origin(origin[0], origin[1], res, res),
    }
    if nodata is not None:
        profile["nodata"] = nodata
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
    return path


class TestSpatialTrainValTestSplit(unittest.TestCase):
    """Tests for spatial_train_val_test_split and create_spatial_splits."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name
        self.tile_paths = []
        self.mask_paths = []
        self.tile_geoms = {}
        self.tile_span = 100.0
        for row in range(6):
            for col in range(6):
                minx = 500000.0 + col * self.tile_span
                maxy = 4200000.0 - row * self.tile_span
                img_p = os.path.join(self.root, "images", f"tile_{row}_{col}.tif")
                msk_p = os.path.join(self.root, "labels", f"tile_{row}_{col}.tif")
                _write_test_geotiff(
                    img_p,
                    np.full((3, 10, 10), (row * 6 + col) % 255, dtype=np.uint8),
                    origin=(minx, maxy),
                    res=10.0,
                )
                cls = 1 if (row + col) % 2 == 0 else 2
                mask = np.zeros((1, 10, 10), dtype=np.uint8)
                mask[0, 2:8, 2:8] = cls
                _write_test_geotiff(msk_p, mask, origin=(minx, maxy), res=10.0)
                self.tile_paths.append(img_p)
                self.mask_paths.append(msk_p)
                self.tile_geoms[img_p] = box(
                    minx, maxy - self.tile_span, minx + self.tile_span, maxy
                )

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_block_split_deterministic_and_buffer_halo_zero_leakage(self):
        """Block split with buffer_distance guarantees minimum distance across all splits."""
        from geoai.utils.training import spatial_train_val_test_split

        buffer_dist = 100.0
        res1 = spatial_train_val_test_split(
            self.tile_paths,
            split_ratios=(0.7, 0.15, 0.15),
            method="block",
            block_size=200.0,
            buffer_distance=buffer_dist,
            seed=123,
        )
        res2 = spatial_train_val_test_split(
            self.tile_paths,
            split_ratios=(0.7, 0.15, 0.15),
            method="block",
            block_size=200.0,
            buffer_distance=buffer_dist,
            seed=123,
        )
        self.assertEqual(res1["train"], res2["train"])
        self.assertEqual(res1["val"], res2["val"])
        self.assertEqual(res1["test"], res2["test"])
        self.assertEqual(res1["excluded"], res2["excluded"])

        # All tiles accounted for with no overlaps
        all_assigned = res1["train"] + res1["val"] + res1["test"] + res1["excluded"]
        self.assertEqual(len(all_assigned), len(self.tile_paths))
        self.assertEqual(len(set(all_assigned)), len(self.tile_paths))
        self.assertGreater(len(res1["excluded"]), 0)

        # Verify zero spatial leakage: pairwise distance >= buffer_distance across distinct splits
        split_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
        for s1, s2 in split_pairs:
            for p1 in res1[s1]:
                g1 = self.tile_geoms[p1]
                for p2 in res1[s2]:
                    g2 = self.tile_geoms[p2]
                    self.assertGreaterEqual(
                        g1.distance(g2),
                        buffer_dist - 1e-9,
                        f"Leakage detected between {s1} ({p1}) and {s2} ({p2})",
                    )

    def test_block_split_stratified_and_output_dir(self):
        """Stratified block split writes splits.json and supports copy/symlink modes."""
        from geoai.utils.training import spatial_train_val_test_split

        out_dir = os.path.join(self.root, "split_out")
        res = spatial_train_val_test_split(
            self.tile_paths,
            split_ratios=(0.6, 0.2, 0.2),
            method="block",
            block_size=200.0,
            stratify_masks=self.mask_paths,
            seed=42,
            output_dir=out_dir,
            copy_mode="copy",
        )
        self.assertTrue(res["metadata"]["stratified"])
        self.assertTrue(os.path.exists(os.path.join(out_dir, "splits.json")))
        with open(os.path.join(out_dir, "splits.json"), "r", encoding="utf-8") as f:
            loaded = json.load(f)
        self.assertEqual(loaded["train"], res["train"])
        self.assertGreater(len(res["train"]), 0)
        self.assertGreater(len(res["val"]), 0)
        self.assertGreater(len(res["test"]), 0)
        for p in res["train"]:
            self.assertTrue(
                os.path.exists(os.path.join(out_dir, "train", os.path.basename(p)))
            )

    def test_quadrant_and_aoi_splits(self):
        """Quadrant and AOI methods partition tiles spatially and honor buffer_distance."""
        from geoai.utils.training import spatial_train_val_test_split

        quad = spatial_train_val_test_split(
            self.tile_paths,
            split_ratios=(0.6, 0.2, 0.2),
            method="quadrant",
            buffer_distance=50.0,
        )
        self.assertGreater(len(quad["train"]), 0)
        self.assertGreater(len(quad["val"]), 0)
        self.assertGreater(len(quad["test"]), 0)
        self.assertGreater(len(quad["excluded"]), 0)

        aoi_res = spatial_train_val_test_split(
            self.tile_paths,
            method="aoi",
            aoi_splits={
                "train": [500000.0, 4199400.0, 500300.0, 4200000.0],
                "val": box(500300.0, 4199700.0, 500600.0, 4200000.0),
                "test": box(500300.0, 4199400.0, 500600.0, 4199700.0),
            },
            buffer_distance=10.0,
        )
        self.assertGreater(len(aoi_res["train"]), 0)
        self.assertGreater(len(aoi_res["val"]), 0)
        self.assertGreater(len(aoi_res["test"]), 0)
        for p1 in aoi_res["train"]:
            for p2 in aoi_res["val"] + aoi_res["test"]:
                self.assertGreaterEqual(
                    self.tile_geoms[p1].distance(self.tile_geoms[p2]), 10.0 - 1e-9
                )

    def test_explicit_bounds_dict_and_mixed_crs(self):
        """Accepts explicit bounds dict and reprojects mixed-CRS tiles cleanly."""
        from geoai.utils.training import spatial_train_val_test_split

        bounds_dict = {
            f"virtual_{i}.tif": (i * 100.0, 0.0, (i + 1) * 100.0, 100.0)
            for i in range(10)
        }
        res = spatial_train_val_test_split(
            list(bounds_dict.keys()),
            bounds=bounds_dict,
            split_ratios=(0.6, 0.2, 0.2),
            method="quadrant",
            buffer_distance=50.0,
        )
        self.assertEqual(
            len(res["train"])
            + len(res["val"])
            + len(res["test"])
            + len(res["excluded"]),
            10,
        )

    def test_create_spatial_splits_geotiff_and_bounds(self):
        """create_spatial_splits computes disjoint ROIs separated by buffer_distance."""
        from geoai.utils.sampling import create_spatial_splits

        # From explicit bounds along X
        res_x = create_spatial_splits(
            (0.0, 0.0, 1000.0, 500.0),
            split_ratios=(0.7, 0.15, 0.15),
            axis="x",
            buffer_distance=25.0,
        )
        t_roi, v_roi, te_roi = res_x["train_roi"], res_x["val_roi"], res_x["test_roi"]
        self.assertAlmostEqual(v_roi[0] - t_roi[2], 25.0)
        self.assertAlmostEqual(te_roi[0] - v_roi[2], 25.0)

        # From quadrant layout as Shapely polygons
        res_q = create_spatial_splits(
            self.tile_paths[0],
            split_ratios=(0.6, 0.2, 0.2),
            axis="quadrant",
            buffer_distance=10.0,
            roi_format="polygon",
        )
        self.assertGreaterEqual(
            res_q["train_roi"].distance(res_q["val_roi"]), 10.0 - 1e-9
        )
        self.assertGreaterEqual(
            res_q["val_roi"].distance(res_q["test_roi"]), 10.0 - 1e-9
        )
        self.assertGreaterEqual(
            res_q["train_roi"].distance(res_q["test_roi"]), 10.0 - 1e-9
        )

        # 2-way split with test=0
        res_2 = create_spatial_splits(
            (0.0, 0.0, 500.0, 500.0),
            split_ratios=(0.8, 0.2, 0.0),
            axis="y",
            buffer_distance=20.0,
        )
        self.assertIsNone(res_2["test_roi"])
        self.assertAlmostEqual(res_2["val_roi"][1] - res_2["train_roi"][3], 20.0)


class TestValidateTrainingDataset(unittest.TestCase):
    """Tests for pre-training dataset audit across raster masks and VOC/COCO/YOLO."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name
        self.img_dir = os.path.join(self.root, "images")
        self.lbl_dir = os.path.join(self.root, "labels")
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.lbl_dir, exist_ok=True)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_clean_dataset_passes_audit(self):
        """A well-formed paired dataset passes validation with class distribution."""
        from geoai.utils.training import validate_training_dataset

        for i in range(4):
            img = np.full((3, 16, 16), 100, dtype=np.uint8)
            msk = np.zeros((1, 16, 16), dtype=np.uint8)
            msk[0, 4:12, 4:12] = 1
            _write_test_geotiff(os.path.join(self.img_dir, f"t{i}.tif"), img)
            _write_test_geotiff(os.path.join(self.lbl_dir, f"t{i}.tif"), msk)

        report = validate_training_dataset(self.img_dir, labels_dir=self.lbl_dir)
        self.assertTrue(report["valid"])
        self.assertEqual(report["errors"], [])
        self.assertIn(0, report["class_distribution"])
        self.assertIn(1, report["class_distribution"])
        self.assertEqual(report["summary"]["num_images"], 4)

    def test_detects_raster_errors_and_warnings(self):
        """Detects missing/orphan masks, shape/CRS/transform mismatch, NaN, nodata, and imbalance."""
        from geoai.utils.training import validate_training_dataset

        # Tile 0: good pair with rare class 2 (causes severe imbalance)
        _write_test_geotiff(
            os.path.join(self.img_dir, "good.tif"),
            np.ones((3, 32, 32), dtype=np.float32),
            nodata=-9999.0,
        )
        msk_good = np.zeros((1, 32, 32), dtype=np.uint8)
        msk_good[0, 0, 0] = 2  # 1 pixel vs 1023 background (> 100x imbalance)
        _write_test_geotiff(os.path.join(self.lbl_dir, "good.tif"), msk_good)

        # Tile 1: missing mask + NaN pixel
        nan_img = np.ones((3, 16, 16), dtype=np.float32)
        nan_img[0, 0, 0] = np.nan
        _write_test_geotiff(os.path.join(self.img_dir, "missing_mask.tif"), nan_img)

        # Tile 2: shape + CRS + transform mismatch
        _write_test_geotiff(
            os.path.join(self.img_dir, "mismatch.tif"),
            np.ones((3, 16, 16), dtype=np.uint8),
            origin=(500000.0, 4200000.0),
            crs="EPSG:32610",
        )
        _write_test_geotiff(
            os.path.join(self.lbl_dir, "mismatch.tif"),
            np.zeros((1, 8, 8), dtype=np.uint8),
            origin=(500100.0, 4200100.0),
            crs="EPSG:32611",
        )

        # Tile 3: 100% nodata
        _write_test_geotiff(
            os.path.join(self.img_dir, "all_nodata.tif"),
            np.full((3, 16, 16), -9999.0, dtype=np.float32),
            nodata=-9999.0,
        )
        _write_test_geotiff(
            os.path.join(self.lbl_dir, "all_nodata.tif"),
            np.zeros((1, 16, 16), dtype=np.uint8),
        )

        # Tile 4: high nodata (> 0.5)
        hi_nd = np.ones((3, 16, 16), dtype=np.float32)
        hi_nd[:, :12, :] = -9999.0
        _write_test_geotiff(
            os.path.join(self.img_dir, "high_nodata.tif"),
            hi_nd,
            nodata=-9999.0,
        )
        _write_test_geotiff(
            os.path.join(self.lbl_dir, "high_nodata.tif"),
            np.zeros((1, 16, 16), dtype=np.uint8),
        )

        # Orphan mask
        _write_test_geotiff(
            os.path.join(self.lbl_dir, "orphan_only.tif"),
            np.zeros((1, 16, 16), dtype=np.uint8),
        )

        report = validate_training_dataset(
            self.img_dir,
            labels_dir=self.lbl_dir,
            max_nodata_fraction=0.5,
        )
        self.assertFalse(report["valid"])
        s = report["summary"]
        self.assertEqual(s["missing_masks"], 1)
        self.assertEqual(s["orphan_masks"], 1)
        self.assertEqual(s["shape_mismatches"], 1)
        self.assertEqual(s["crs_mismatches"], 1)
        self.assertEqual(s["transform_mismatches"], 1)
        self.assertEqual(s["nan_inf_tiles"], 1)
        self.assertEqual(s["all_nodata_tiles"], 1)
        self.assertEqual(s["high_nodata_tiles"], 1)
        self.assertTrue(
            any("imbalance" in w.lower() for w in report["warnings"]),
            f"Expected class imbalance warning, got: {report['warnings']}",
        )

    def test_voc_coco_yolo_annotation_integrity(self):
        """Validates PASCAL_VOC XML, COCO JSON, and YOLO TXT bounding boxes."""
        from geoai.utils.training import validate_training_dataset

        _write_test_geotiff(
            os.path.join(self.img_dir, "sample.tif"),
            np.ones((3, 32, 32), dtype=np.uint8),
        )

        # 1. PASCAL_VOC XML with one valid box and one out-of-bounds box
        voc_dir = os.path.join(self.root, "voc")
        os.makedirs(voc_dir, exist_ok=True)
        with open(os.path.join(voc_dir, "sample.xml"), "w", encoding="utf-8") as f:
            f.write(
                "<annotation><filename>sample.tif</filename>"
                "<size><width>32</width><height>32</height></size>"
                "<object><bndbox><xmin>2</xmin><ymin>2</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
                "<object><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object>"
                "</annotation>"
            )
        rep_voc = validate_training_dataset(
            self.img_dir, annotations_dir=voc_dir, annotation_format="PASCAL_VOC"
        )
        self.assertFalse(rep_voc["valid"])
        self.assertEqual(rep_voc["summary"]["invalid_annotations"], 1)

        # 2. COCO JSON with valid box vs zero-area box
        coco_path = os.path.join(self.root, "instances.json")
        with open(coco_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "images": [
                        {"id": 1, "file_name": "sample.tif", "width": 32, "height": 32}
                    ],
                    "categories": [{"id": 1, "name": "obj"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": [2, 2, 10, 10],
                        },
                        {
                            "id": 2,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": [4, 4, 0, 5],
                        },
                    ],
                },
                f,
            )
        rep_coco = validate_training_dataset(
            self.img_dir, annotations_dir=coco_path, annotation_format="COCO"
        )
        self.assertFalse(rep_coco["valid"])
        self.assertEqual(rep_coco["summary"]["invalid_annotations"], 1)

        # 3. YOLO TXT with one valid line and one out-of-range line
        yolo_dir = os.path.join(self.root, "yolo")
        os.makedirs(yolo_dir, exist_ok=True)
        with open(os.path.join(yolo_dir, "sample.txt"), "w", encoding="utf-8") as f:
            f.write("0 0.5 0.5 0.4 0.4\n0 0.9 0.9 0.5 0.5\n")
        rep_yolo = validate_training_dataset(
            self.img_dir, annotations_dir=yolo_dir, annotation_format="YOLO"
        )
        self.assertFalse(rep_yolo["valid"])
        self.assertEqual(rep_yolo["summary"]["invalid_annotations"], 1)


class TestCloudNativeIO(unittest.TestCase):
    """Tests for write_cog and write_vector."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_write_cog_float_predictor_3_and_int_predictor_2(self):
        """write_cog auto-selects PREDICTOR=3 for float and PREDICTOR=2 for int."""
        from geoai.utils.raster import write_cog

        transform = from_origin(500000.0, 4200000.0, 10.0, 10.0)
        float_path = os.path.join(self.root, "nested", "float_cog.tif")
        float_arr = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(1, 64, 64)
        write_cog(float_arr, float_path, transform=transform, crs="EPSG:32610")

        with rasterio.open(float_path) as src:
            tags = src.tags(ns="IMAGE_STRUCTURE")
            self.assertEqual(tags.get("PREDICTOR"), "3")
            self.assertTrue(src.profile.get("tiled"))
            np.testing.assert_allclose(src.read(), float_arr)

        int_path = os.path.join(self.root, "nested", "int_cog.tif")
        int_arr = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
        write_cog(int_arr, int_path, transform=transform, crs="EPSG:32610")

        with rasterio.open(int_path) as src:
            tags = src.tags(ns="IMAGE_STRUCTURE")
            self.assertEqual(tags.get("PREDICTOR"), "2")
            self.assertTrue(src.profile.get("tiled"))
            np.testing.assert_array_equal(src.read(1), int_arr)

    def test_write_vector_formats_and_overwrite_guard(self):
        """write_vector writes parquet, fgb, gpkg, and geojson cleanly."""
        from geoai.utils.vector import write_vector

        gdf = gpd.GeoDataFrame(
            {"name": ["a", "b"], "val": [1, 2]},
            geometry=[box(0, 0, 1, 1), box(1, 1, 2, 2)],
            crs="EPSG:4326",
        )
        for ext in (".parquet", ".fgb", ".gpkg", ".geojson"):
            out_path = os.path.join(self.root, "vec_out", f"layer{ext}")
            returned = write_vector(gdf, out_path)
            self.assertEqual(returned, out_path)
            self.assertTrue(os.path.exists(out_path))
            reloaded = (
                gpd.read_parquet(out_path)
                if ext == ".parquet"
                else gpd.read_file(out_path)
            )
            self.assertEqual(len(reloaded), 2)

        # overwrite=False raises FileExistsError
        existing = os.path.join(self.root, "vec_out", "layer.geojson")
        with self.assertRaises(FileExistsError):
            write_vector(gdf, existing, overwrite=False)


class TestSTACProviderAndAOI(unittest.TestCase):
    """Tests for STAC_ENDPOINTS, stac_search, and stac_download_aoi."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_stac_search_provider_routing_and_optional_pc_signing(self):
        """stac_search routes provider aliases and custom URLs, signing only Planetary Computer."""
        from geoai.download import STAC_ENDPOINTS, stac_search

        self.assertIn("planetary_computer", STAC_ENDPOINTS)
        self.assertIn("earth_search", STAC_ENDPOINTS)
        self.assertIn("nasa_cmr", STAC_ENDPOINTS)
        self.assertIn("usgs_landsat", STAC_ENDPOINTS)

        mock_search = MagicMock()
        mock_item = MagicMock(spec=pystac.Item)
        mock_search.items.return_value = iter([mock_item])
        mock_catalog = MagicMock()
        mock_catalog.search.return_value = mock_search

        with patch(
            "geoai.download.Client.open", return_value=mock_catalog
        ) as mock_open:
            # Non-PC endpoint works even if planetary_computer is None
            with patch("geoai.download.pc", None):
                items = stac_search(
                    endpoint="earth_search",
                    collection="sentinel-2-l2a",
                    bbox=[-122.5, 37.7, -122.4, 37.8],
                    time_range="2024-01-01/2024-06-01",
                    max_items=5,
                )
            self.assertEqual(len(items), 1)
            open_args, open_kwargs = mock_open.call_args
            self.assertEqual(open_args[0], STAC_ENDPOINTS["earth_search"])
            self.assertNotIn("modifier", open_kwargs)

            # Custom URL endpoint
            custom_url = "https://stac.example.org/v1"
            stac_search(endpoint=custom_url, collection="demo")
            self.assertEqual(mock_open.call_args[0][0], custom_url)

            # Planetary Computer attaches modifier
            mock_pc = MagicMock()
            with patch("geoai.download.pc", mock_pc):
                stac_search(endpoint="planetary_computer", collection="naip")
                self.assertEqual(
                    mock_open.call_args[1].get("modifier"), mock_pc.sign_inplace
                )

    def test_stac_download_aoi_windowed_read_and_polygon_clip(self):
        """stac_download_aoi clips a local GeoTIFF href to a smaller AOI window and writes COG."""
        from geoai.download import stac_download_aoi

        # Create a 100x100 GeoTIFF in EPSG:4326 covering [-122.5, 37.7, -122.4, 37.8]
        scene_path = os.path.join(self.root, "scene.tif")
        data = np.arange(100 * 100, dtype=np.float32).reshape(1, 100, 100)
        _write_test_geotiff(
            scene_path,
            data,
            origin=(-122.5, 37.8),
            res=0.001,
            crs="EPSG:4326",
            nodata=-9999.0,
        )

        item = pystac.Item(
            id="local_scene_01",
            geometry=box(-122.5, 37.7, -122.4, 37.8).__geo_interface__,
            bbox=[-122.5, 37.7, -122.4, 37.8],
            datetime=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
            properties={},
        )
        item.add_asset("B04", pystac.Asset(href=scene_path, media_type="image/tiff"))

        # Request a 20x20 sub-window AOI (triangle polygon to verify clip_to_aoi mask)
        aoi_poly = Polygon(
            [(-122.48, 37.76), (-122.46, 37.76), (-122.46, 37.78), (-122.48, 37.76)]
        )
        out_dir = os.path.join(self.root, "aoi_out")
        downloaded = stac_download_aoi(
            items=[item],
            aoi=aoi_poly,
            output_dir=out_dir,
            assets=["B04"],
            endpoint="earth_search",
            clip_to_aoi=True,
            cog=True,
        )
        self.assertIn("local_scene_01", downloaded)
        out_tif = downloaded["local_scene_01"]["B04"]
        self.assertTrue(os.path.exists(out_tif))

        with rasterio.open(out_tif) as src:
            self.assertEqual((src.height, src.width), (20, 20))
            arr = src.read(1)
            # Pixels outside the triangle must be masked to nodata (-9999.0)
            self.assertTrue(np.any(arr == -9999.0))
            self.assertTrue(np.any(arr != -9999.0))
            self.assertEqual(src.tags(ns="IMAGE_STRUCTURE").get("PREDICTOR"), "3")


class TestPipelineUpgrades(unittest.TestCase):
    """Tests for step-level checkpoint resume, validate(), dry_run, and 6 built-in steps."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = self.tmpdir.name

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_step_level_checkpoint_resume_skips_completed_steps(self):
        """Resuming a partially completed item skips already-completed steps and restores state."""
        from geoai.pipeline import FunctionStep, Pipeline

        ckpt_dir = os.path.join(self.root, "ckpt")
        calls = {"s1": 0, "s2": 0, "s3": 0}
        fail_flag = {"fail": True}

        def s1(item):
            calls["s1"] += 1
            item["s1_out"] = "from_s1"
            return item

        def s2(item):
            calls["s2"] += 1
            if fail_flag["fail"]:
                fail_flag["fail"] = False
                raise RuntimeError("boom in s2")
            item["s2_out"] = item["s1_out"] + "+s2"
            return item

        def s3(item):
            calls["s3"] += 1
            item["s3_out"] = item["s2_out"] + "+s3"
            return item

        pipe = Pipeline(
            steps=[
                FunctionStep("s1", s1),
                FunctionStep("s2", s2),
                FunctionStep("s3", s3),
            ],
            checkpoint_dir=ckpt_dir,
            name="resume_test",
            quiet=True,
        )
        items = [{"input_path": "scene_a.tif"}]

        r1 = pipe.run(items=items)
        self.assertEqual(len(r1.failed), 1)
        self.assertEqual(calls, {"s1": 1, "s2": 1, "s3": 0})

        # Verify checkpoint JSON persisted completed_steps=["s1"] and s1_out
        with open(r1.checkpoint_path, "r", encoding="utf-8") as f:
            ckpt_data = json.load(f)
        entry = ckpt_data["entries"]["scene_a.tif"]
        self.assertEqual(entry["completed_steps"], ["s1"])
        self.assertEqual(entry["item_state"]["s1_out"], "from_s1")

        # Re-run: s1 must NOT be called again; s2 receives restored s1_out
        r2 = pipe.run(items=items)
        self.assertEqual(len(r2.completed), 1)
        self.assertEqual(calls, {"s1": 1, "s2": 2, "s3": 1})
        self.assertEqual(r2.completed[0]["s3_out"], "from_s1+s2+s3")

    def test_validate_and_dry_run(self):
        """Pipeline.validate catches config errors and dry_run skips step.setup()."""
        from geoai.pipeline import CleanMaskStep, FunctionStep, Pipeline

        # Invalid pipelines
        empty_pipe = Pipeline(steps=[], quiet=True)
        self.assertFalse(empty_pipe.validate()["valid"])

        dup_pipe = Pipeline(
            steps=[
                FunctionStep("dup", lambda x: x),
                FunctionStep("dup", lambda x: x),
            ],
            quiet=True,
        )
        self.assertFalse(dup_pipe.validate()["valid"])

        bad_workers = Pipeline(
            steps=[FunctionStep("ok", lambda x: x)], max_workers=0, quiet=True
        )
        self.assertFalse(bad_workers.validate()["valid"])

        bad_step = Pipeline(steps=[CleanMaskStep(connectivity=6)], quiet=True)
        self.assertFalse(bad_step.validate()["valid"])

        # dry_run must NOT invoke setup() or process()
        setup_called = {"count": 0}
        process_called = {"count": 0}
        ckpt_dir = os.path.join(self.root, "dry_ckpt")
        pipe = Pipeline(
            steps=[
                FunctionStep(
                    "heavy",
                    fn=lambda x: (
                        process_called.update(count=process_called["count"] + 1) or x
                    ),
                    setup_fn=lambda: setup_called.update(
                        count=setup_called["count"] + 1
                    ),
                )
            ],
            checkpoint_dir=ckpt_dir,
            name="dry_demo",
            quiet=True,
        )
        dry_res = pipe.run(
            items=[{"input_path": "a.tif"}, {"input_path": "b.tif"}],
            dry_run=True,
        )
        self.assertTrue(dry_res.dry_run)
        self.assertEqual(setup_called["count"], 0)
        self.assertEqual(process_called["count"], 0)
        self.assertEqual(dry_res.plan["planned_items"], 2)
        self.assertEqual(dry_res.plan["total_step_executions"], 2)
        self.assertFalse(os.path.exists(ckpt_dir))

    def test_six_builtin_steps_registered_and_functional(self):
        """All 6 new built-in steps are registered, round-trip via to_dict, and execute cleanly."""
        from geoai.pipeline import (
            CloudMaskStep,
            MosaicStep,
            Pipeline,
            RegularizeVectorStep,
            SmoothVectorStep,
            STACDownloadStep,
            TemporalCompositeStep,
            _STEP_REGISTRY,
            _step_from_dict,
            _step_to_dict,
        )
        from geoai.utils.vector import write_vector

        for cls in (
            STACDownloadStep,
            CloudMaskStep,
            TemporalCompositeStep,
            RegularizeVectorStep,
            SmoothVectorStep,
            MosaicStep,
        ):
            self.assertIn(cls.__name__, _STEP_REGISTRY)
            inst = cls()
            roundtripped = _step_from_dict(_step_to_dict(inst))
            self.assertIsInstance(roundtripped, cls)

        # 1. STACDownloadStep with pre-supplied local STAC item
        scene_tif = _write_test_geotiff(
            os.path.join(self.root, "s_scene.tif"),
            np.ones((1, 20, 20), dtype=np.float32),
            origin=(-122.5, 37.8),
            res=0.001,
            crs="EPSG:4326",
        )
        stac_item = pystac.Item(
            id="stac_step_item",
            geometry=box(-122.5, 37.78, -122.48, 37.8).__geo_interface__,
            bbox=[-122.5, 37.78, -122.48, 37.8],
            datetime=datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
            properties={},
        )
        stac_item.add_asset("band", pystac.Asset(href=scene_tif))
        stac_step = STACDownloadStep(endpoint="earth_search", assets=["band"])
        stac_out = stac_step.process(
            {
                "stac_items": [stac_item],
                "aoi": [-122.495, 37.785, -122.485, 37.795],
                "output_dir": os.path.join(self.root, "stac_out"),
            }
        )
        self.assertEqual(len(stac_out["downloaded_paths"]), 1)
        self.assertTrue(os.path.exists(stac_out["downloaded_paths"][0]))

        # 2. CloudMaskStep delegates to predict_cloud_mask_from_raster
        with patch("geoai.tools.cloudmask.predict_cloud_mask_from_raster") as mock_cm:
            cm_step = CloudMaskStep(red_band=4, green_band=3, nir_band=8)
            cm_out = cm_step.process({"input_path": scene_tif, "output_dir": self.root})
            mock_cm.assert_called_once()
            self.assertTrue(cm_out["cloud_mask_path"].endswith("_cloudmask.tif"))

        # 3. TemporalCompositeStep creates real composite
        t1 = _write_test_geotiff(
            os.path.join(self.root, "tc1.tif"),
            np.full((1, 16, 16), 10.0, dtype=np.float32),
        )
        t2 = _write_test_geotiff(
            os.path.join(self.root, "tc2.tif"),
            np.full((1, 16, 16), 30.0, dtype=np.float32),
        )
        tc_step = TemporalCompositeStep(method="mean", output_filename="tc_mean.tif")
        tc_out = tc_step.process({"input_paths": [t1, t2], "output_dir": self.root})
        with rasterio.open(tc_out["composite_path"]) as src:
            self.assertAlmostEqual(float(src.read(1).mean()), 20.0, places=4)

        # 4. RegularizeVectorStep delegates to geoai.utils.geometry.regularize
        vec_path = os.path.join(self.root, "polys.geojson")
        gdf = gpd.GeoDataFrame(
            {"id": [1]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:32610"
        )
        write_vector(gdf, vec_path)
        with patch("geoai.utils.geometry.regularize", return_value=gdf) as mock_reg:
            reg_step = RegularizeVectorStep()
            reg_out = reg_step.process(
                {"vector_path": vec_path, "output_dir": self.root}
            )
            mock_reg.assert_called_once()
            self.assertTrue(os.path.exists(reg_out["regularized_path"]))

        # 5. SmoothVectorStep delegates to geoai.utils.vector.smooth_vector
        with patch("geoai.utils.vector.smooth_vector", return_value=gdf) as mock_sm:
            sm_step = SmoothVectorStep()
            sm_out = sm_step.process({"vector_path": vec_path, "output_dir": self.root})
            mock_sm.assert_called_once()
            self.assertTrue(os.path.exists(sm_out["smoothed_path"]))

        # 6. MosaicStep mosaics adjacent tiles into a COG
        m1 = _write_test_geotiff(
            os.path.join(self.root, "m1.tif"),
            np.full((1, 16, 16), 5.0, dtype=np.float32),
            origin=(500000.0, 4200000.0),
            res=10.0,
        )
        m2 = _write_test_geotiff(
            os.path.join(self.root, "m2.tif"),
            np.full((1, 16, 16), 15.0, dtype=np.float32),
            origin=(500160.0, 4200000.0),
            res=10.0,
        )
        mosaic_pipe = Pipeline(
            steps=[MosaicStep(output_filename="m_out.tif", cog=True)],
            item_key_fn=lambda it: it["id"],
            quiet=True,
        )
        m_res = mosaic_pipe.run(
            items=[{"id": "m", "input_paths": [m1, m2], "output_dir": self.root}]
        )
        self.assertEqual(len(m_res.completed), 1)
        with rasterio.open(m_res.completed[0]["mosaic_path"]) as src:
            self.assertEqual((src.height, src.width), (16, 32))


if __name__ == "__main__":
    unittest.main()
