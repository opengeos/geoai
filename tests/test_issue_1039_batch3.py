"""Regression tests for Issue #1039 Batch 3: Geospatial I/O, Tiling,
Regularization, Sampling, Time-Series, Download, Pipeline & Lazy-Import Fixes.
"""

import datetime
import json
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
import zipfile
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_bounds, from_origin
from shapely.affinity import rotate as shapely_rotate
from shapely.geometry import Polygon, box


def _write_tif(
    path,
    data,
    crs="EPSG:32617",
    transform=None,
    nodata=None,
):
    """Write a 2D or 3D numpy array as a GeoTIFF."""
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    count, height, width = data.shape
    if transform is None:
        transform = from_origin(0.0, float(height), 1.0, 1.0)
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": data.dtype,
        "crs": crs,
        "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


# ---------------------------------------------------------------------------
# 1. geoai/utils/raster.py
# ---------------------------------------------------------------------------


class TestRasterFixes(unittest.TestCase):
    """Regression tests for geoai.utils.raster fixes."""

    def test_get_raster_info_preserves_geographic_resolution(self):
        from geoai.utils.raster import get_raster_info

        with tempfile.TemporaryDirectory() as tmp:
            tif = _write_tif(
                os.path.join(tmp, "geo.tif"),
                np.ones((10, 10), dtype=np.uint8),
                crs="EPSG:4326",
                transform=from_origin(-120.0, 40.0, 0.0001, 0.0001),
            )
            info = get_raster_info(tif)
            self.assertAlmostEqual(info["resolution"][0], 0.0001, places=7)
            self.assertAlmostEqual(info["resolution"][1], 0.0001, places=7)
            self.assertGreater(info["resolution"][0], 0.0)

    def test_raster_to_vector_masks_nodata_and_float_probabilities(self):
        from geoai.utils.raster import raster_to_vector

        with tempfile.TemporaryDirectory() as tmp:
            # Float probability raster in [0, 1] with NaN nodata
            arr = np.full((20, 20), 0.1, dtype=np.float32)
            arr[2:10, 2:10] = 0.85
            arr[12:18, 12:18] = np.nan
            tif = _write_tif(
                os.path.join(tmp, "prob.tif"),
                arr,
                nodata=float("nan"),
            )
            gdf = raster_to_vector(tif, threshold=0.5, min_area=1)
            self.assertEqual(len(gdf), 1)
            self.assertAlmostEqual(gdf.geometry.area.iloc[0], 64.0, places=3)

            # Integer raster with numeric nodata > threshold must not be vectorized
            int_arr = np.zeros((20, 20), dtype=np.uint8)
            int_arr[2:8, 2:8] = 2
            int_arr[10:18, 10:18] = 255  # nodata
            tif_int = _write_tif(
                os.path.join(tmp, "int_nd.tif"),
                int_arr,
                nodata=255,
            )
            gdf_int = raster_to_vector(tif_int, threshold=0, min_area=1)
            self.assertEqual(len(gdf_int), 1)
            self.assertEqual(int(gdf_int["class"].iloc[0]), 2)

            # Explicit class_values also respects nodata
            gdf_cls = raster_to_vector(tif_int, class_values=[2, 255], min_area=1)
            self.assertEqual(len(gdf_cls), 1)
            self.assertEqual(int(gdf_cls["class"].iloc[0]), 2)

            # Float32 discrete label raster with adjacent labels 1.0 and 2.0
            # must preserve both distinct labels instead of merging into class 1
            flt_lbl = np.zeros((20, 20), dtype=np.float32)
            flt_lbl[2:10, 2:8] = 1.0
            flt_lbl[2:10, 8:14] = 2.0
            tif_flt_lbl = _write_tif(os.path.join(tmp, "flt_lbl.tif"), flt_lbl)
            gdf_flt_lbl = raster_to_vector(tif_flt_lbl, threshold=0, min_area=1)
            self.assertEqual(len(gdf_flt_lbl), 2)
            self.assertEqual(sorted(int(c) for c in gdf_flt_lbl["class"]), [1, 2])

    def test_raster_to_vector_batch_reprojects_mismatched_crs(self):
        from geoai.utils.raster import raster_to_vector_batch

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = os.path.join(tmp, "in")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(in_dir)

            arr = np.zeros((10, 10), dtype=np.uint8)
            arr[2:8, 2:8] = 1
            # Tile 1 in EPSG:32617
            _write_tif(
                os.path.join(in_dir, "a.tif"),
                arr,
                crs="EPSG:32617",
                transform=from_origin(500000.0, 4000000.0, 10.0, 10.0),
            )
            # Tile 2 in EPSG:4326
            _write_tif(
                os.path.join(in_dir, "b.tif"),
                arr,
                crs="EPSG:4326",
                transform=from_origin(-81.0, 36.0, 0.0001, 0.0001),
            )

            merged = raster_to_vector_batch(
                in_dir,
                out_dir,
                min_area=1,
                merge_output=True,
            )
            self.assertIsNotNone(merged)
            self.assertEqual(len(merged), 2)
            self.assertIsNotNone(merged.crs)
            # Both polygons should now be in the first tile's CRS (projected meters or deg)
            bounds = merged.total_bounds
            self.assertTrue(np.all(np.isfinite(bounds)))

    def test_vector_to_raster_missing_attribute_field_raises(self):
        from geoai.utils.raster import vector_to_raster

        gdf = gpd.GeoDataFrame(
            {"present": [5]},
            geometry=[box(2, 2, 8, 8)],
            crs="EPSG:32617",
        )
        with self.assertRaises(ValueError):
            vector_to_raster(
                gdf,
                attribute_field="missing_col",
                output_shape=(10, 10),
                transform=from_origin(0.0, 10.0, 1.0, 1.0),
                crs="EPSG:32617",
            )

    def test_masks_to_vector_scale_detection_and_parent_dir(self):
        from geoai.utils.raster import masks_to_vector

        with tempfile.TemporaryDirectory() as tmp:
            # Binary {0, 1} mask with default mask_threshold=0.5
            bin_arr = np.zeros((32, 32), dtype=np.uint8)
            bin_arr[6:24, 6:24] = 1
            bin_tif = _write_tif(os.path.join(tmp, "bin_mask.tif"), bin_arr)
            nested_out = os.path.join(tmp, "nested", "sub", "buildings.geojson")

            gdf_bin = masks_to_vector(
                bin_tif,
                output_path=nested_out,
                mask_threshold=0.5,
                min_object_area=10,
            )
            self.assertEqual(len(gdf_bin), 1)
            self.assertTrue(os.path.isfile(nested_out))

            # [0, 255] uint8 mask with mask_threshold=0.5 -> threshold 127.5
            u8_arr = np.zeros((32, 32), dtype=np.uint8)
            u8_arr[6:24, 6:24] = 200
            u8_tif = _write_tif(os.path.join(tmp, "u8_mask.tif"), u8_arr)
            gdf_u8 = masks_to_vector(u8_tif, mask_threshold=0.5, min_object_area=10)
            self.assertEqual(len(gdf_u8), 1)

            # [0, 1] uint8 mask with nodata=255 must exclude nodata from both
            # scale detection and foreground selection.
            nd_arr = np.full((32, 32), 255, dtype=np.uint8)
            nd_arr[4:28, 4:28] = 0
            nd_arr[8:20, 8:20] = 1
            nd_tif = _write_tif(
                os.path.join(tmp, "bin_nodata255.tif"), nd_arr, nodata=255
            )
            gdf_nd = masks_to_vector(nd_tif, mask_threshold=0.5, min_object_area=10)
            self.assertEqual(len(gdf_nd), 1)
            # Polygon area should correspond to the 12x12 foreground square,
            # not the 255 nodata border.
            self.assertLess(gdf_nd.geometry.area.iloc[0], 200.0)
            self.assertGreater(gdf_nd.geometry.area.iloc[0], 80.0)

    def test_read_vector_signed_geoparquet_url_dispatches_to_read_parquet(self):
        from geoai.utils.raster import read_vector

        expected = gpd.GeoDataFrame(
            {"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"
        )
        signed_url = "https://example.com/buildings.parquet?sv=2023&sig=abc123"
        with patch(
            "geoai.utils.raster.gpd.read_parquet", return_value=expected
        ) as mock_pq:
            out = read_vector(signed_url)
        mock_pq.assert_called_once_with(signed_url)
        self.assertEqual(len(out), 1)

    def test_mosaic_geotiffs_predictor_by_dtype_and_stack_bands_parent_dir(self):
        from geoai.utils.raster import mosaic_geotiffs, stack_bands

        with tempfile.TemporaryDirectory() as tmp:
            # Float raster mosaic should request PREDICTOR=3
            float_dir = os.path.join(tmp, "float_in")
            os.makedirs(float_dir)
            _write_tif(
                os.path.join(float_dir, "a.tif"),
                np.ones((16, 16), dtype=np.float32) * 1.5,
            )
            out_float = os.path.join(tmp, "mosaic_float.tif")

            captured_opts = []
            try:
                from osgeo import gdal
            except ImportError:
                self.skipTest("GDAL Python bindings not available")

            orig_translate_opts = gdal.TranslateOptions

            def spy_translate_opts(*args, **kwargs):
                captured_opts.append(kwargs.get("creationOptions"))
                return orig_translate_opts(*args, **kwargs)

            with patch.object(gdal, "TranslateOptions", side_effect=spy_translate_opts):
                ok = mosaic_geotiffs(float_dir, out_float)
            self.assertTrue(ok)
            self.assertTrue(os.path.isfile(out_float))
            self.assertIn("PREDICTOR=3", captured_opts[-1])

            # Integer raster mosaic should request PREDICTOR=2
            int_dir = os.path.join(tmp, "int_in")
            os.makedirs(int_dir)
            _write_tif(
                os.path.join(int_dir, "a.tif"),
                np.ones((16, 16), dtype=np.uint8) * 5,
            )
            out_int = os.path.join(tmp, "mosaic_int.tif")
            captured_opts.clear()
            with patch.object(gdal, "TranslateOptions", side_effect=spy_translate_opts):
                ok_int = mosaic_geotiffs(int_dir, out_int)
            self.assertTrue(ok_int)
            self.assertIn("PREDICTOR=2", captured_opts[-1])

            # Complex float raster (GDT_CFloat32) must NOT request PREDICTOR=3
            cfloat_dir = os.path.join(tmp, "cfloat_in")
            os.makedirs(cfloat_dir)
            drv = gdal.GetDriverByName("GTiff")
            cds = drv.Create(
                os.path.join(cfloat_dir, "c.tif"), 16, 16, 1, gdal.GDT_CFloat32
            )
            cds.SetGeoTransform((0.0, 1.0, 0.0, 16.0, 0.0, -1.0))
            cds.GetRasterBand(1).WriteArray(
                np.ones((16, 16), dtype=np.complex64) * (1.0 + 2.0j)
            )
            cds = None
            out_cfloat = os.path.join(tmp, "mosaic_cfloat.tif")
            captured_opts.clear()
            with patch.object(gdal, "TranslateOptions", side_effect=spy_translate_opts):
                ok_cf = mosaic_geotiffs(cfloat_dir, out_cfloat)
            self.assertTrue(ok_cf)
            self.assertIn("PREDICTOR=2", captured_opts[-1])
            self.assertNotIn("PREDICTOR=3", captured_opts[-1])

            # stack_bands creates missing parent directory
            b1 = _write_tif(
                os.path.join(tmp, "b1.tif"), np.ones((8, 8), dtype=np.uint8)
            )
            b2 = _write_tif(
                os.path.join(tmp, "b2.tif"), np.full((8, 8), 2, dtype=np.uint8)
            )
            nested_stack = os.path.join(tmp, "deep", "dir", "stacked.tif")
            stack_bands([b1, b2], nested_stack, output_format="GTiff")
            self.assertTrue(os.path.isfile(nested_stack))

    def test_clean_instance_mask_nan_nodata_and_large_neighbor_ids(self):
        from geoai.utils.raster import clean_instance_mask

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Float mask with NaN nodata
            arr = np.zeros((30, 30), dtype=np.float32)
            arr[4:20, 4:20] = 1.0
            arr[10:12, 10:12] = 0.0  # interior hole
            arr[24:28, 24:28] = np.nan  # NaN nodata
            in_tif = _write_tif(
                os.path.join(tmp, "nan_inst.tif"), arr, nodata=float("nan")
            )
            out_tif = os.path.join(tmp, "nan_inst_clean.tif")
            clean_instance_mask(
                in_tif, out_tif, min_area=10, fill_holes=True, smooth=False
            )
            with rasterio.open(out_tif) as src:
                out = src.read(1)
            self.assertEqual(out[10, 10], 1.0)
            self.assertTrue(np.isnan(out[25, 25]))

            # 2) Huge integer IDs (> 1_000_000) with interior hole must not OOM in bincount
            big_id = 50_000_000
            big_arr = np.zeros((30, 30), dtype=np.int32)
            big_arr[4:20, 4:20] = big_id
            big_arr[10:12, 10:12] = 0  # interior hole surrounded by big_id
            in_big = _write_tif(os.path.join(tmp, "big_id.tif"), big_arr)
            out_big = os.path.join(tmp, "big_id_clean.tif")
            clean_instance_mask(
                in_big, out_big, min_area=10, fill_holes=True, smooth=False
            )
            with rasterio.open(out_big) as src:
                out_b = src.read(1)
            self.assertEqual(int(out_b[10, 10]), big_id)


# ---------------------------------------------------------------------------
# 2. geoai/utils/training.py
# ---------------------------------------------------------------------------


class TestTrainingFixes(unittest.TestCase):
    """Regression tests for geoai.utils.training fixes."""

    def test_training_module_does_not_eagerly_import_torchgeo(self):
        code = (
            "import sys; sys.modules['torchgeo'] = None; "
            "import geoai.utils.training as t; "
            "assert hasattr(t, 'export_geotiff_tiles')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Importing geoai.utils.training failed without torchgeo: {proc.stderr}",
        )

    def test_export_geotiff_tiles_preserves_uint16_and_float_scale_on_augmentation(
        self,
    ):
        import albumentations as A
        from geoai.utils.training import export_geotiff_tiles

        geom_flip = A.Compose([A.HorizontalFlip(p=1.0)])

        with tempfile.TemporaryDirectory() as tmp:
            # uint16 raster with values > 255 (previously wrapped modulo 256)
            u16_img = np.full((3, 32, 32), 1000, dtype=np.uint16)
            u16_img[:, :, :16] = 4000
            u16_tif = _write_tif(os.path.join(tmp, "u16.tif"), u16_img)

            out_u16 = os.path.join(tmp, "out_u16")
            export_geotiff_tiles(
                u16_tif,
                out_u16,
                tile_size=32,
                stride=32,
                apply_augmentation=True,
                augmentation_count=1,
                augmentation_transforms=geom_flip,
                quiet=True,
            )
            aug_tif = os.path.join(out_u16, "images", "tile_000001.tif")
            with rasterio.open(aug_tif) as src:
                aug = src.read()
            self.assertEqual(aug.dtype, np.uint16)
            self.assertGreater(int(aug.max()), 3500)
            # HorizontalFlip moved the 4000 region from left to right
            self.assertGreater(int(aug[0, 0, -1]), 3500)
            self.assertLess(int(aug[0, 0, 0]), 1500)

            # float32 raster in [0, 1] must stay in [0, 1] after augmentation
            f32_img = np.full((3, 32, 32), 0.2, dtype=np.float32)
            f32_img[:, :, :16] = 0.8
            f32_tif = _write_tif(os.path.join(tmp, "f32.tif"), f32_img)

            out_f32 = os.path.join(tmp, "out_f32")
            export_geotiff_tiles(
                f32_tif,
                out_f32,
                tile_size=32,
                stride=32,
                apply_augmentation=True,
                augmentation_count=1,
                augmentation_transforms=geom_flip,
                quiet=True,
            )
            aug_f32_tif = os.path.join(out_f32, "images", "tile_000001.tif")
            with rasterio.open(aug_f32_tif) as src:
                aug_f = src.read()
            self.assertEqual(aug_f.dtype, np.float32)
            self.assertLessEqual(float(aug_f.max()), 1.0)
            self.assertAlmostEqual(float(aug_f[0, 0, -1]), 0.8, places=2)
            self.assertAlmostEqual(float(aug_f[0, 0, 0]), 0.2, places=2)

    def test_export_geotiff_tiles_supports_geoparquet_and_reuses_class_src(self):
        from geoai.utils.training import export_geotiff_tiles

        with tempfile.TemporaryDirectory() as tmp:
            img_tif = _write_tif(
                os.path.join(tmp, "img.tif"),
                np.full((3, 64, 64), 100, dtype=np.uint8),
            )
            # GeoParquet vector class file
            gdf = gpd.GeoDataFrame(
                {"class": ["building"]},
                geometry=[box(10, 10, 40, 40)],
                crs="EPSG:32617",
            )
            pq_path = os.path.join(tmp, "labels.parquet")
            gdf.to_parquet(pq_path)

            out_pq = os.path.join(tmp, "out_pq")
            export_geotiff_tiles(
                img_tif,
                out_pq,
                in_class_data=pq_path,
                tile_size=32,
                stride=32,
                quiet=True,
            )
            self.assertTrue(
                os.path.isfile(os.path.join(out_pq, "labels", "tile_000000.tif"))
            )

            # Raster class file should not be reopened once per tile
            mask_arr = np.zeros((64, 64), dtype=np.uint8)
            mask_arr[5:60, 5:60] = 1
            mask_tif = _write_tif(os.path.join(tmp, "mask.tif"), mask_arr)

            open_count = 0
            orig_open = rasterio.open

            def counting_open(fp, *args, **kwargs):
                nonlocal open_count
                if os.path.abspath(str(fp)) == os.path.abspath(mask_tif):
                    open_count += 1
                return orig_open(fp, *args, **kwargs)

            out_r = os.path.join(tmp, "out_r")
            with patch("geoai.utils.training.rasterio.open", side_effect=counting_open):
                export_geotiff_tiles(
                    img_tif,
                    out_r,
                    in_class_data=mask_tif,
                    tile_size=16,
                    stride=16,
                    quiet=True,
                )
            # 16 tiles, yet mask_tif opened at most 3 times (detect, load classes, single open handle)
            self.assertLessEqual(open_count, 3)

    def test_batch_coco_and_yolo_off_by_one_and_one_based_ids(self):
        from geoai.utils.training import export_geotiff_tiles_batch

        with tempfile.TemporaryDirectory() as tmp:
            img_dir = os.path.join(tmp, "imgs")
            msk_dir = os.path.join(tmp, "msks")
            os.makedirs(img_dir)
            os.makedirs(msk_dir)

            _write_tif(
                os.path.join(img_dir, "scene1.tif"),
                np.full((3, 16, 16), 120, dtype=np.uint8),
            )
            # Single 4x4 square at rows 2..5, cols 3..6 (inclusive -> width=4, height=4)
            mask = np.zeros((16, 16), dtype=np.uint8)
            mask[2:6, 3:7] = 1
            _write_tif(os.path.join(msk_dir, "scene1.tif"), mask)

            # COCO check
            out_coco = os.path.join(tmp, "out_coco")
            export_geotiff_tiles_batch(
                images_folder=img_dir,
                masks_folder=msk_dir,
                output_folder=out_coco,
                tile_size=16,
                stride=16,
                metadata_format="COCO",
                quiet=True,
            )
            with open(os.path.join(out_coco, "annotations", "instances.json")) as f:
                coco = json.load(f)
            self.assertEqual(len(coco["annotations"]), 1)
            ann = coco["annotations"][0]
            self.assertEqual(ann["id"], 1)  # 1-based COCO annotation ID
            self.assertEqual(ann["bbox"], [3, 2, 4, 4])

            # YOLO check (also include a 1x1 pixel object to catch 0-width bug)
            mask_1px = np.zeros((16, 16), dtype=np.uint8)
            mask_1px[4, 5] = 1
            _write_tif(os.path.join(msk_dir, "scene1.tif"), mask_1px)

            out_yolo = os.path.join(tmp, "out_yolo")
            export_geotiff_tiles_batch(
                images_folder=img_dir,
                masks_folder=msk_dir,
                output_folder=out_yolo,
                tile_size=16,
                stride=16,
                metadata_format="YOLO",
                quiet=True,
            )
            yolo_txt = os.path.join(out_yolo, "labels", "scene1_000000.txt")
            with open(yolo_txt) as f:
                parts = f.read().strip().split()
            cls_id, xc, yc, w, h = (
                int(parts[0]),
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
            )
            self.assertEqual(cls_id, 0)
            self.assertAlmostEqual(w, 1.0 / 16.0, places=5)
            self.assertAlmostEqual(h, 1.0 / 16.0, places=5)
            self.assertAlmostEqual(xc, 5.5 / 16.0, places=5)
            self.assertAlmostEqual(yc, 4.5 / 16.0, places=5)

    def test_export_training_data_joint_rotation_and_constant_band(self):
        from geoai.utils.training import export_training_data

        with tempfile.TemporaryDirectory() as tmp:
            # Asymmetric feature in top-left quadrant of 32x32 image
            img = np.zeros((3, 32, 32), dtype=np.uint8)
            img[0, 2:10, 2:10] = 200  # non-constant band with feature in top-left
            img[1, :, :] = 150  # constant band (must not overflow uint8)
            img[2, 2:10, 2:10] = 200
            img_tif = _write_tif(
                os.path.join(tmp, "asym.tif"),
                img,
                transform=from_origin(0.0, 32.0, 1.0, 1.0),
            )
            # Polygon matching rows 2..10, cols 2..10 -> x in [2, 10], y in [22, 30]
            gdf = gpd.GeoDataFrame(
                {"class": [1]},
                geometry=[box(2.0, 22.0, 10.0, 30.0)],
                crs="EPSG:32617",
            )
            vec_path = os.path.join(tmp, "poly.geojson")
            gdf.to_file(vec_path, driver="GeoJSON")

            out_rot = os.path.join(tmp, "out_rot")
            export_training_data(
                in_raster=img_tif,
                out_folder=out_rot,
                in_class_data=vec_path,
                tile_size_x=32,
                tile_size_y=32,
                rotation_angle=90,
                save_geotiff=True,
                quiet=True,
            )
            with rasterio.open(
                os.path.join(out_rot, "images", "tile_000000.tif")
            ) as ds_img:
                rot_img = ds_img.read()
            with rasterio.open(
                os.path.join(out_rot, "labels", "tile_000000.tif")
            ) as ds_lbl:
                rot_lbl = ds_lbl.read(1)

            # Both rotated image feature and rotated label mask must align!
            img_mask = rot_img[0] > 100
            lbl_mask = rot_lbl > 0
            self.assertTrue(np.any(img_mask))
            self.assertTrue(np.any(lbl_mask))
            # Original top-left quadrant should now be empty after 90-degree rotation
            self.assertFalse(np.any(lbl_mask[2:10, 2:10]))
            overlap = np.logical_and(img_mask, lbl_mask).sum()
            union = np.logical_or(img_mask, lbl_mask).sum()
            self.assertGreater(overlap / union, 0.9)

            # PASCAL_VOC XML bbox must rotate with the image (for 90-deg CCW
            # rotation of [2..10, 2..10] in 32x32 -> col [2..10], row [22..30])
            import xml.etree.ElementTree as ET

            xml_path = os.path.join(out_rot, "annotations", "tile_000000.xml")
            root = ET.parse(xml_path).getroot()
            bndbox = root.find("object/bndbox")
            self.assertIsNotNone(bndbox)
            self.assertEqual(int(bndbox.find("xmin").text), 2)
            self.assertEqual(int(bndbox.find("ymin").text), 22)
            self.assertEqual(int(bndbox.find("xmax").text), 10)
            self.assertEqual(int(bndbox.find("ymax").text), 30)

            # COCO bbox must also rotate with the image
            out_coco = os.path.join(tmp, "out_rot_coco")
            export_training_data(
                in_raster=img_tif,
                out_folder=out_coco,
                in_class_data=vec_path,
                tile_size_x=32,
                tile_size_y=32,
                rotation_angle=90,
                metadata_format="COCO",
                save_geotiff=True,
                quiet=True,
            )
            with open(os.path.join(out_coco, "annotations", "instances.json")) as f:
                coco = json.load(f)
            self.assertEqual(coco["annotations"][0]["bbox"], [2, 22, 8, 8])

            # uint32 precision must be preserved on quarter-turn and non-quarter-turn
            u32_val = 16777217  # 2^24 + 1 (truncated by float32)
            u32_img = np.full((1, 32, 32), u32_val, dtype=np.uint32)
            u32_tif = _write_tif(
                os.path.join(tmp, "u32.tif"),
                u32_img,
                transform=from_origin(0.0, 32.0, 1.0, 1.0),
            )
            out_u32_90 = os.path.join(tmp, "out_u32_90")
            export_training_data(
                in_raster=u32_tif,
                out_folder=out_u32_90,
                in_class_data=vec_path,
                tile_size_x=32,
                tile_size_y=32,
                rotation_angle=90,
                save_geotiff=True,
                quiet=True,
            )
            with rasterio.open(
                os.path.join(out_u32_90, "images", "tile_000000.tif")
            ) as ds_u32:
                arr_90 = ds_u32.read(1)
            self.assertEqual(arr_90.dtype, np.uint32)
            self.assertTrue(np.all(arr_90 == u32_val))

            out_u32_45 = os.path.join(tmp, "out_u32_45")
            export_training_data(
                in_raster=u32_tif,
                out_folder=out_u32_45,
                in_class_data=vec_path,
                tile_size_x=32,
                tile_size_y=32,
                rotation_angle=45,
                save_geotiff=True,
                quiet=True,
            )
            with rasterio.open(
                os.path.join(out_u32_45, "images", "tile_000000.tif")
            ) as ds_u32_45:
                arr_45 = ds_u32_45.read(1)
            self.assertEqual(arr_45.dtype, np.uint32)
            self.assertEqual(int(arr_45[16, 16]), u32_val)

    def test_export_training_data_rotated_subpixel_bounds_transform_and_nodata(self):
        import xml.etree.ElementTree as ET
        from geoai.utils.training import (
            _compute_feature_pixel_bbox,
            export_training_data,
        )

        # 1. Sub-pixel rotated feature must not collapse to zero width/height
        wt = from_origin(0.0, 32.0, 1.0, 1.0)
        tiny_poly = box(10.2, 20.2, 10.45, 20.45)
        bbox_rot = _compute_feature_pixel_bbox(
            tiny_poly,
            box(0.0, 0.0, 32.0, 32.0),
            wt,
            32,
            32,
            rotation_angle=35.0,
        )
        self.assertIsNotNone(bbox_rot)
        xmin, ymin, xmax, ymax = bbox_rot
        self.assertGreaterEqual(xmax - xmin, 1)
        self.assertGreaterEqual(ymax - ymin, 1)

        with tempfile.TemporaryDirectory() as tmp:
            # 2. Rotated GeoTIFF transform maps rotated pixel centers back to
            #    the exact source world coordinates (quarter-turn 90 deg)
            img = np.zeros((1, 32, 32), dtype=np.uint8)
            img[0, 3, 4] = 250  # single marker pixel at (row=3, col=4)
            img_tif = _write_tif(
                os.path.join(tmp, "marker.tif"),
                img,
                transform=from_origin(100.0, 200.0, 2.0, 2.0),
            )
            vec_gdf = gpd.GeoDataFrame(
                {"class": [1]},
                geometry=[box(106.0, 190.0, 112.0, 196.0)],
                crs="EPSG:32617",
            )
            vec_path = os.path.join(tmp, "marker.geojson")
            vec_gdf.to_file(vec_path, driver="GeoJSON")

            out_90 = os.path.join(tmp, "out_90")
            export_training_data(
                in_raster=img_tif,
                out_folder=out_90,
                in_class_data=vec_path,
                tile_size_x=32,
                tile_size_y=32,
                rotation_angle=90,
                save_geotiff=True,
                quiet=True,
            )
            with rasterio.open(img_tif) as src_orig:
                orig_transform = src_orig.transform
            with rasterio.open(
                os.path.join(out_90, "images", "tile_000000.tif")
            ) as ds_rot_img:
                rot_arr = ds_rot_img.read(1)
                rot_transform = ds_rot_img.transform
            with rasterio.open(
                os.path.join(out_90, "labels", "tile_000000.tif")
            ) as ds_rot_lbl:
                self.assertEqual(ds_rot_lbl.transform, rot_transform)

            # In np.rot90(k=1), (row=3, col=4) moves to (row_out=27, col_out=3)
            r_out, c_out = np.argwhere(rot_arr == 250)[0]
            self.assertEqual((int(r_out), int(c_out)), (27, 3))
            wx_in, wy_in = orig_transform * (4.5, 3.5)
            wx_out, wy_out = rot_transform * (c_out + 0.5, r_out + 0.5)
            self.assertAlmostEqual(wx_out, wx_in, places=6)
            self.assertAlmostEqual(wy_out, wy_in, places=6)

            # XML georeference transform matches rotated GeoTIFF transform
            xml_root = ET.parse(
                os.path.join(out_90, "annotations", "tile_000000.xml")
            ).getroot()
            self.assertEqual(
                xml_root.find("georeference/transform").text,
                str(rot_transform).replace("\n", ""),
            )

            # 3. Rectangular chip (64x32) rotated +30 deg CCW: feature in bottom-right
            #    (x in [48, 56], y in [4, 12], i.e., col 48..56, row 20..28) rotates
            #    into the visible chip and must be selected and rasterized.
            rect_img = np.full((1, 32, 64), 100, dtype=np.uint8)
            rect_tif = _write_tif(
                os.path.join(tmp, "rect.tif"),
                rect_img,
                transform=from_origin(0.0, 32.0, 1.0, 1.0),
            )
            br_gdf = gpd.GeoDataFrame(
                {"class": [1]},
                geometry=[box(48.0, 4.0, 56.0, 12.0)],
                crs="EPSG:32617",
            )
            br_path = os.path.join(tmp, "br.geojson")
            br_gdf.to_file(br_path, driver="GeoJSON")

            out_rect = os.path.join(tmp, "out_rect_30")
            stats, _ = export_training_data(
                in_raster=rect_tif,
                out_folder=out_rect,
                in_class_data=br_path,
                tile_size_x=64,
                tile_size_y=32,
                rotation_angle=30,
                metadata_format="COCO",
                save_geotiff=True,
                quiet=True,
            )
            self.assertEqual(stats["tiles_with_features"], 1)
            with rasterio.open(
                os.path.join(out_rect, "labels", "tile_000000.tif")
            ) as ds_lbl_rect:
                self.assertGreater(np.count_nonzero(ds_lbl_rect.read(1)), 10)
                rect_rot_transform = ds_lbl_rect.transform
            with open(os.path.join(out_rect, "annotations", "instances.json")) as f:
                coco_rect = json.load(f)
            self.assertEqual(len(coco_rect["annotations"]), 1)
            self.assertEqual(
                coco_rect["images"][0]["transform"], str(rect_rot_transform)
            )

            # 4. Non-quarter-turn (45 deg) with nodata=-9999 keeps nodata out of
            #    bilinear interpolation and restores nodata in empty corners/nodata.
            nd_img = np.full((1, 32, 32), 100, dtype=np.int16)
            nd_img[0, :8, :] = -9999
            nd_tif = _write_tif(
                os.path.join(tmp, "nd_rot.tif"),
                nd_img,
                transform=from_origin(0.0, 32.0, 1.0, 1.0),
                nodata=-9999,
            )
            center_gdf = gpd.GeoDataFrame(
                {"class": [1]},
                geometry=[box(12.0, 12.0, 20.0, 20.0)],
                crs="EPSG:32617",
            )
            center_path = os.path.join(tmp, "center.geojson")
            center_gdf.to_file(center_path, driver="GeoJSON")

            out_nd45 = os.path.join(tmp, "out_nd_45")
            export_training_data(
                in_raster=nd_tif,
                out_folder=out_nd45,
                in_class_data=center_path,
                tile_size_x=32,
                tile_size_y=32,
                rotation_angle=45,
                save_geotiff=True,
                quiet=True,
            )
            with rasterio.open(
                os.path.join(out_nd45, "images", "tile_000000.tif")
            ) as ds_nd45:
                arr_nd45 = ds_nd45.read(1)
            self.assertEqual(arr_nd45.dtype, np.int16)
            # Every pixel must be either valid (~100) or exact nodata (-9999),
            # never a blended negative value like -4950.
            valid_pixels = arr_nd45[arr_nd45 != -9999]
            self.assertGreater(valid_pixels.size, 0)
            self.assertTrue(np.all(valid_pixels == 100))
            # Rotated corners outside original tile must be restored to -9999
            self.assertEqual(int(arr_nd45[0, 0]), -9999)


# ---------------------------------------------------------------------------
# 3. geoai/utils/geometry.py
# ---------------------------------------------------------------------------


class TestGeometryFixes(unittest.TestCase):
    """Regression tests for geoai.utils.geometry fixes."""

    def test_regularization_preserves_angle_centroid_attributes_and_zero_area(self):
        from geoai.utils.geometry import (
            adaptive_regularization,
            hybrid_regularization,
            regularization,
        )

        # Building rotated 30 degrees (previously snapped to 0/90 degrees!)
        base_rect = box(100.0, 200.0, 120.0, 210.0)
        rot_rect = shapely_rotate(base_rect, 30.0, origin="centroid")
        degenerate = Polygon([(0, 0), (1, 0), (2, 0), (0, 0)])  # area == 0

        gdf = gpd.GeoDataFrame(
            {"building_id": ["b1", "b2"], "height": [12.5, 0.0]},
            geometry=[rot_rect, degenerate],
            crs="EPSG:32617",
        )

        for fn in (regularization, hybrid_regularization, adaptive_regularization):
            out = fn(gdf)
            self.assertIsInstance(out, gpd.GeoDataFrame)
            self.assertEqual(out.crs, gdf.crs)
            # Attributes preserved
            self.assertEqual(list(out["building_id"]), ["b1", "b2"])
            self.assertEqual(list(out["height"]), [12.5, 0.0])
            # Centroid of rotated building preserved accurately (no drift)
            orig_c = rot_rect.centroid
            new_c = out.geometry.iloc[0].centroid
            self.assertLess(orig_c.distance(new_c), 0.5)

    def test_dominant_angle_histogram_handles_89_0_wrap(self):
        from geoai.utils.geometry import _dominant_angle_histogram

        # Build a polyline whose two main segments sit on either side of the
        # 89/0 wrap boundary (89.4 deg and 0.4 deg, length 10 each) plus a
        # single slightly longer noise segment at 45 deg (length 11).
        # With circular 3-bin smoothing, the 89/0 peak combines to beat 45 deg.
        a1 = np.radians(89.4)
        a2 = np.radians(0.4)
        a_noise = np.radians(45.0)
        p0 = np.array([0.0, 0.0])
        p1 = p0 + 10.0 * np.array([np.cos(a1), np.sin(a1)])
        p2 = p1 + 10.0 * np.array([np.cos(a2), np.sin(a2)])
        p3 = p2 + 11.0 * np.array([np.cos(a_noise), np.sin(a_noise)])
        coords = np.vstack([p0, p1, p2, p3])
        dom, _, _ = _dominant_angle_histogram(coords)
        self.assertIn(dom, (0.0, 89.0))

    def test_regularize_missing_dependency_raises_import_error(self):
        from geoai.utils.geometry import regularize

        gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32617")
        with patch.dict(sys.modules, {"buildingregulariser": None}):
            with self.assertRaisesRegex(ImportError, "pip install buildingregulariser"):
                regularize(gdf)


# ---------------------------------------------------------------------------
# 4. geoai/utils/vector.py
# ---------------------------------------------------------------------------


class TestVectorFixes(unittest.TestCase):
    """Regression tests for geoai.utils.vector fixes."""

    def test_add_geometric_properties_restores_geographic_crs_and_elongation(self):
        from geoai.utils.vector import add_geometric_properties

        poly = box(-84.0, 35.9, -83.99, 35.91)
        gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[poly], crs="EPSG:4326")
        out = add_geometric_properties(
            gdf,
            properties=["area", "elongation", "bounds", "centroid_x", "centroid_y"],
        )
        self.assertEqual(out.crs, gdf.crs)
        self.assertGreater(out["area_m2"].iloc[0], 0)
        self.assertGreater(out["elongation"].iloc[0], 0)
        # Coordinate-valued properties must be in the returned CRS (EPSG:4326)
        self.assertAlmostEqual(float(out["minx"].iloc[0]), -84.0, places=5)
        self.assertAlmostEqual(float(out["miny"].iloc[0]), 35.9, places=5)
        self.assertAlmostEqual(float(out["maxx"].iloc[0]), -83.99, places=5)
        self.assertAlmostEqual(float(out["maxy"].iloc[0]), 35.91, places=5)
        self.assertAlmostEqual(float(out["centroid_x"].iloc[0]), -83.995, places=4)
        self.assertAlmostEqual(float(out["centroid_y"].iloc[0]), 35.905, places=4)

    def test_geojson_to_coords_stringio_and_null_empty_geometries(self):
        from geoai.utils.vector import geojson_to_coords

        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {"type": "Point", "coordinates": [10.0, 20.0]},
                },
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": None,
                },
            ],
        }
        coords_dict = geojson_to_coords(fc)
        self.assertEqual(len(coords_dict), 1)
        self.assertAlmostEqual(coords_dict[0][0], 10.0)
        self.assertAlmostEqual(coords_dict[0][1], 20.0)

        # Also works when passed as raw GeoJSON string
        coords_str = geojson_to_coords(json.dumps(fc))
        self.assertEqual(len(coords_str), 1)

    def test_smooth_vector_missing_dependency_raises_import_error(self):
        from geoai.utils.vector import smooth_vector

        gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32617")
        with patch.dict(sys.modules, {"smoothify": None}):
            with self.assertRaisesRegex(ImportError, "pip install smoothify"):
                smooth_vector(gdf)


# ---------------------------------------------------------------------------
# 5. geoai/utils/sampling.py
# ---------------------------------------------------------------------------


class TestSamplingFixes(unittest.TestCase):
    """Regression tests for geoai.utils.sampling fixes."""

    def test_raster_dataset_is_top_level_picklable(self):
        from geoai.utils import sampling
        from tests.test_utils_sampling import fake_torchgeo_modules

        with patch.dict(sys.modules, fake_torchgeo_modules()):
            ds = sampling.create_raster_dataset("images", is_image=True)
            self.assertEqual(type(ds).__qualname__, "_GeoAIRasterDataset")
            self.assertEqual(type(ds).__module__, "geoai.utils.sampling")
            # Round-trip pickle check (required for DataLoader num_workers > 0)
            raw = pickle.dumps(ds)
            restored = pickle.loads(raw)
            self.assertEqual(restored.is_image, True)
            self.assertEqual(restored.kwargs["paths"], "images")

    def test_default_segmentation_model_handles_odd_chip_size(self):
        import torch
        from geoai.utils.sampling import _default_segmentation_model

        model = _default_segmentation_model(num_channels=3, num_classes=2)
        model.eval()
        x = torch.randn(1, 3, 17, 19)
        with torch.no_grad():
            out = model(x)
        self.assertEqual(tuple(out.shape), (1, 2, 17, 19))

    def test_create_torchgeo_segmentation_dataloaders_roi_and_warning(self):
        from geoai.utils import sampling
        from tests.test_utils_sampling import fake_torchgeo_modules

        with patch.dict(sys.modules, fake_torchgeo_modules()):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                sampling.create_torchgeo_segmentation_dataloaders(
                    "images", "masks", chip_size=16, train_length=2, val_length=1
                )
            self.assertTrue(
                any("train_roi" in str(item.message) for item in w),
                "Expected warning when train_roi and val_roi are both None",
            )

            with warnings.catch_warnings(record=True) as w2:
                warnings.simplefilter("always")
                loaders = sampling.create_torchgeo_segmentation_dataloaders(
                    "images",
                    "masks",
                    chip_size=16,
                    train_length=2,
                    val_length=1,
                    train_roi="roi_train",
                    val_roi="roi_val",
                )
            self.assertFalse(any("train_roi" in str(item.message) for item in w2))
            self.assertEqual(loaders["train"].sampler.kwargs["roi"], "roi_train")
            self.assertEqual(loaders["val"].sampler.kwargs["roi"], "roi_val")


# ---------------------------------------------------------------------------
# 6. geoai/tools/ (timeseries, cloudmask, multiclean, __init__)
# ---------------------------------------------------------------------------


class TestToolsFixes(unittest.TestCase):
    """Regression tests for geoai.tools fixes."""

    def test_timeseries_nan_nodata_and_ratio_thresholding(self):
        from geoai.tools.timeseries import (
            calculate_spectral_index_timeseries,
            calculate_temporal_statistics,
            create_temporal_composite,
            detect_change,
        )

        with tempfile.TemporaryDirectory() as tmp:
            # Create two aligned float32 rasters with NaN nodata
            a1 = np.full((4, 10, 10), 100.0, dtype=np.float32)
            a1[3, :, :] = 300.0  # NIR
            a1[:, 0:2, 0:2] = np.nan

            a2 = np.full((4, 10, 10), 100.0, dtype=np.float32)
            a2[0, 5:8, 5:8] = 250.0  # changed region (ratio=2.5)
            a2[3, :, :] = 300.0
            a2[:, 0:2, 0:2] = np.nan

            f1 = _write_tif(os.path.join(tmp, "s1.tif"), a1, nodata=float("nan"))
            f2 = _write_tif(os.path.join(tmp, "s2.tif"), a2, nodata=float("nan"))

            # Composite handles NaN nodata
            comp_out = os.path.join(tmp, "comp.tif")
            create_temporal_composite([f1, f2], comp_out, method="mean", verbose=False)
            with rasterio.open(comp_out) as src:
                comp = src.read(1)
            self.assertTrue(np.isnan(comp[0, 0]))
            self.assertAlmostEqual(float(comp[9, 9]), 100.0, places=3)

            # Spectral index timeseries handles NaN nodata
            ndvi_out = os.path.join(tmp, "ndvi.tif")
            calculate_spectral_index_timeseries(
                [f1, f2], ndvi_out, index_type="NDVI", verbose=False
            )
            with rasterio.open(ndvi_out) as src:
                ndvi = src.read(1)
            self.assertTrue(np.isnan(ndvi[0, 0]))
            self.assertAlmostEqual(float(ndvi[9, 9]), 0.5, places=3)

            # detect_change with method="ratio" and threshold: unchanged (ratio=1.0) -> 0
            chg_out = os.path.join(tmp, "chg.tif")
            detect_change(
                f1, f2, chg_out, method="ratio", threshold=0.5, bands=[1], verbose=False
            )
            with rasterio.open(chg_out) as src:
                chg = src.read(1)
            self.assertEqual(int(chg[0, 0]), 255)  # nodata
            self.assertEqual(int(chg[9, 9]), 0)  # unchanged (ratio == 1.0)
            self.assertEqual(int(chg[6, 6]), 1)  # changed (ratio == 2.5)

            # Identical valid zero pixels (nodata=None) must be treated as unchanged
            z1 = np.zeros((1, 8, 8), dtype=np.float32)
            z1[0, 4:6, 4:6] = 100.0
            z2 = np.zeros((1, 8, 8), dtype=np.float32)
            z2[0, 4:6, 4:6] = 250.0  # ratio = 2.5
            zf1 = _write_tif(os.path.join(tmp, "z1.tif"), z1)
            zf2 = _write_tif(os.path.join(tmp, "z2.tif"), z2)
            z_out = os.path.join(tmp, "z_chg.tif")
            detect_change(
                zf1,
                zf2,
                z_out,
                method="ratio",
                threshold=0.5,
                bands=[1],
                nodata=None,
                verbose=False,
            )
            with rasterio.open(z_out) as src:
                z_chg = src.read(1)
            self.assertEqual(int(z_chg[0, 0]), 0)  # both zero -> unchanged
            self.assertEqual(int(z_chg[5, 5]), 1)  # ratio 2.5 -> changed

            # Temporal statistics count excludes NaN nodata
            stat_out = os.path.join(tmp, "stats.tif")
            calculate_temporal_statistics(
                [f1, f2], stat_out, statistics=["mean", "count"], verbose=False
            )
            with rasterio.open(stat_out) as src:
                cnt = src.read(2)
            self.assertEqual(float(cnt[0, 0]), 0.0)
            self.assertEqual(float(cnt[9, 9]), 2.0)

    def test_cloud_free_composite_avoids_duplicate_basename_collisions(self):
        from geoai.tools import timeseries

        with tempfile.TemporaryDirectory() as tmp:
            d1 = os.path.join(tmp, "d1")
            d2 = os.path.join(tmp, "d2")
            mask_dir = os.path.join(tmp, "masks")
            os.makedirs(d1)
            os.makedirs(d2)

            arr = np.full((3, 8, 8), 50, dtype=np.uint8)
            p1 = _write_tif(os.path.join(d1, "scene.tif"), arr)
            p2 = _write_tif(os.path.join(d2, "scene.tif"), arr)
            out = os.path.join(tmp, "out.tif")

            with (
                patch("geoai.tools.cloudmask.check_omnicloudmask_available"),
                patch(
                    "geoai.tools.cloudmask.predict_cloud_mask",
                    return_value=np.zeros((8, 8), dtype=np.uint8),
                ),
                patch(
                    "geoai.tools.cloudmask.create_cloud_free_mask",
                    return_value=np.ones((8, 8), dtype=np.uint8),
                ),
            ):
                timeseries.create_cloud_free_composite(
                    [p1, p2], out, cloud_mask_dir=mask_dir, verbose=False
                )

            saved_masks = sorted(os.listdir(mask_dir))
            self.assertEqual(len(saved_masks), 2)
            self.assertEqual(
                saved_masks, ["0000_scene_clearmask.tif", "0001_scene_clearmask.tif"]
            )

    def test_cloudmask_empty_stats_and_confidence_path(self):
        from geoai.tools.cloudmask import (
            calculate_cloud_statistics,
            predict_cloud_mask_from_raster,
        )

        stats = calculate_cloud_statistics(np.array([], dtype=np.uint8))
        self.assertEqual(stats["total_pixels"], 0)
        self.assertEqual(stats["clear_percent"], 0.0)
        self.assertEqual(stats["cloud_percent"], 0.0)
        self.assertEqual(stats["shadow_percent"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            in_tif = _write_tif(
                os.path.join(tmp, "in.tiff"), np.ones((3, 8, 8), dtype=np.uint8)
            )
            # Directory contains '.tif' and file uses '.tiff'
            weird_dir = os.path.join(tmp, "my.tif.dir")
            os.makedirs(weird_dir)
            out_path = os.path.join(weird_dir, "mask.tiff")

            with (
                patch("geoai.tools.cloudmask.check_omnicloudmask_available"),
                patch(
                    "geoai.tools.cloudmask.predict_cloud_mask",
                    return_value=(
                        np.zeros((8, 8), dtype=np.uint8),
                        np.ones((8, 8), dtype=np.float32),
                    ),
                ),
            ):
                predict_cloud_mask_from_raster(in_tif, out_path, export_confidence=True)

            self.assertTrue(os.path.isfile(out_path))
            self.assertTrue(
                os.path.isfile(os.path.join(weird_dir, "mask_confidence.tiff"))
            )

    def test_multiclean_preserves_integer_dtype(self):
        from geoai.tools import multiclean

        with tempfile.TemporaryDirectory() as tmp:
            arr = np.ones((10, 10), dtype=np.uint8)
            arr[0, 0] = 255
            in_tif = _write_tif(os.path.join(tmp, "in.tif"), arr, nodata=255)
            out_tif = os.path.join(tmp, "out.tif")

            with (
                patch.object(multiclean, "check_multiclean_available"),
                patch.object(
                    multiclean,
                    "clean_segmentation_mask",
                    side_effect=lambda m, **kw: m.copy(),
                ),
            ):
                multiclean.clean_raster(in_tif, out_tif)

            with rasterio.open(out_tif) as src:
                self.assertEqual(src.dtypes[0], "uint8")
                self.assertEqual(src.nodata, 255)

            # Explicit out-of-range nodata (-9999) on uint8 input must retain
            # a compatible floating dtype so Rasterio can write it cleanly.
            out_neg = os.path.join(tmp, "out_neg.tif")
            with (
                patch.object(multiclean, "check_multiclean_available"),
                patch.object(
                    multiclean,
                    "clean_segmentation_mask",
                    side_effect=lambda m, **kw: m.copy(),
                ),
            ):
                multiclean.clean_raster(in_tif, out_neg, nodata=-9999)
            with rasterio.open(out_neg) as src:
                self.assertEqual(src.dtypes[0], "float32")
                self.assertEqual(src.nodata, -9999.0)

            # Large int32 nodata sentinel (2147483646, unrepresentable in float32)
            # must be preserved exactly without float32 rounding corruption.
            sentinel = 2147483646
            i32_arr = np.ones((10, 10), dtype=np.int32)
            i32_arr[0, 0] = sentinel
            i32_tif = _write_tif(
                os.path.join(tmp, "in_i32.tif"), i32_arr, nodata=sentinel
            )
            out_i32 = os.path.join(tmp, "out_i32.tif")
            with (
                patch.object(multiclean, "check_multiclean_available"),
                patch.object(
                    multiclean,
                    "clean_segmentation_mask",
                    side_effect=lambda m, **kw: m.copy(),
                ),
            ):
                multiclean.clean_raster(i32_tif, out_i32, fill_nan=False)
            with rasterio.open(out_i32) as src:
                out_data = src.read(1)
                self.assertEqual(src.dtypes[0], "int32")
                self.assertEqual(int(src.nodata), sentinel)
                self.assertEqual(int(out_data[0, 0]), sentinel)
                self.assertEqual(int(out_data[1, 1]), 1)

            # When fill_nan=True fills NaN pixels, those filled values must not
            # be overwritten back with nodata.
            out_i32_filled = os.path.join(tmp, "out_i32_filled.tif")
            with (
                patch.object(multiclean, "check_multiclean_available"),
                patch.object(
                    multiclean,
                    "clean_segmentation_mask",
                    side_effect=lambda m, **kw: np.nan_to_num(m, nan=2.0),
                ),
            ):
                multiclean.clean_raster(i32_tif, out_i32_filled, fill_nan=True)
            with rasterio.open(out_i32_filled) as src:
                filled_data = src.read(1)
                self.assertEqual(src.dtypes[0], "int32")
                self.assertEqual(int(filled_data[0, 0]), 2)

    def test_tools_init_is_lazy_without_importing_torch_or_sr(self):
        code = (
            "import sys; import geoai.tools; "
            "assert 'torch' not in sys.modules, 'torch loaded eagerly'; "
            "assert 'geoai.tools.sr' not in sys.modules, 'sr loaded eagerly'; "
            "assert 'detect_change' in dir(geoai.tools)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"geoai.tools lazy import check failed: {proc.stderr}",
        )

        # Star import must succeed even when optional deps (omegaconf/torch) are missing
        star_code = (
            "import sys; sys.modules['omegaconf'] = None; "
            "sys.modules['torch'] = None; "
            "ns = {}; exec('from geoai.tools import *', ns); "
            "assert 'detect_change' in ns; "
            "assert 'clean_raster' in ns; "
            "assert 'predict_cloud_mask' in ns; "
            "assert 'super_resolution' not in ns; "
            "assert 'geoai.tools.sr' not in sys.modules"
        )
        star_proc = subprocess.run(
            [sys.executable, "-c", star_code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            star_proc.returncode,
            0,
            f"from geoai.tools import * failed without omegaconf/torch: {star_proc.stderr}",
        )


# ---------------------------------------------------------------------------
# 7. geoai/download.py, geoai/utils/download.py, geoai/ftw.py
# ---------------------------------------------------------------------------


class TestDownloadAndFtwFixes(unittest.TestCase):
    """Regression tests for download.py, utils/download.py, and ftw.py."""

    def test_pc_stac_search_max_items_zero_returns_empty(self):
        from geoai.download import pc_stac_search

        fake_search = MagicMock()
        fake_search.items.return_value = iter([MagicMock(), MagicMock()])
        fake_catalog = MagicMock()
        fake_catalog.search.return_value = fake_search

        with patch("geoai.download.Client.open", return_value=fake_catalog):
            items = pc_stac_search("sentinel-2-l2a", max_items=0, quiet=True)
        self.assertEqual(items, [])
        fake_search.items.assert_not_called()

    def test_pc_stac_download_signs_per_asset_with_unsigned_item_and_recovers(self):
        import pystac
        from geoai.download import pc_stac_download

        item1 = pystac.Item(
            id="scene_abc",
            geometry=None,
            bbox=None,
            datetime=datetime.datetime(2024, 1, 1),
            properties={},
        )
        for band in ("B02", "B03", "B04"):
            item1.add_asset(
                band,
                pystac.Asset(
                    href=f"https://example.com/{band}.tif",
                    media_type="image/tiff",
                ),
            )

        item2 = pystac.Item(
            id="scene_err",
            geometry=None,
            bbox=None,
            datetime=datetime.datetime(2024, 1, 2),
            properties={},
        )
        item2.add_asset(
            "B02",
            pystac.Asset(
                href="https://example.com/err_B02.tif",
                media_type="image/tiff",
            ),
        )

        resp = MagicMock()
        resp.headers = {"content-length": "4"}
        resp.iter_content.return_value = [b"data"]

        seen_hrefs = []

        def fake_sign(it):
            if it.id == "scene_err":
                raise ConnectionError("transient signing error")
            # Record that we always receive the original unsigned item
            seen_hrefs.append(it.assets["B02"].href)
            signed = it.clone()
            for a in signed.assets.values():
                a.href = f"{a.href}?sig=fresh_{len(seen_hrefs)}"
            return signed

        import requests as _requests

        call_counts = {}

        def fake_get(url, *args, **kwargs):
            # Simulate SAS expiry (403) once on B04 so worker must refresh
            if "B04.tif" in url and call_counts.get("B04", 0) == 0:
                call_counts["B04"] = 1
                err_resp = MagicMock()
                err_resp.status_code = 403
                err_resp.raise_for_status.side_effect = _requests.HTTPError(
                    "403 Forbidden", response=err_resp
                )
                return err_resp
            return resp

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("geoai.download.pc.sign", side_effect=fake_sign) as mock_sign,
                patch("geoai.download.requests.get", side_effect=fake_get),
            ):
                results = pc_stac_download(
                    [item2, item1], output_dir=tmp, max_workers=1
                )

            # 1 failing sign on item2 + 1 initial sign on item1 + 1 refresh on 403
            self.assertEqual(mock_sign.call_count, 3)
            # Every sign call received the original unsigned href (never double-signed)
            self.assertEqual(seen_hrefs, ["https://example.com/B02.tif"] * 2)
            # Transient signing failure on item2 did not abort item1
            self.assertEqual(results["scene_err"], {})
            self.assertEqual(set(results["scene_abc"].keys()), {"B02", "B03", "B04"})
            # Verify 64 KiB streaming chunk size was passed to iter_content
            self.assertEqual(resp.iter_content.call_args[0][0], 65536)

    def test_download_http_session_has_retry_adapter(self):
        from geoai.download import _get_http_session

        session = _get_http_session()
        adapter = session.get_adapter("https://example.com")
        self.assertIsNotNone(adapter.max_retries)
        self.assertGreaterEqual(adapter.max_retries.total, 1)

    def test_download_pc_stac_item_reproject_match_and_urlparse(self):
        import rioxarray as rxr
        from geoai.download import download_pc_stac_item

        with tempfile.TemporaryDirectory() as tmp:
            # 10m band (8x8 covering 0..80m) and 20m band (4x4 covering 0..80m)
            b10_path = _write_tif(
                os.path.join(tmp, "b10.tif"),
                np.full((1, 8, 8), 10, dtype=np.uint16),
                transform=from_bounds(0.0, 0.0, 80.0, 80.0, 8, 8),
            )
            b20_path = _write_tif(
                os.path.join(tmp, "b20.tif"),
                np.full((1, 4, 4), 20, dtype=np.uint16),
                transform=from_bounds(0.0, 0.0, 80.0, 80.0, 4, 4),
            )

            fake_item = MagicMock(
                id="item_1",
                assets={
                    "B02": MagicMock(href=b10_path),
                    "B11": MagicMock(href=b20_path),
                },
            )
            fake_search = MagicMock()
            fake_search.items.return_value = iter([fake_item])
            fake_catalog = MagicMock()
            fake_catalog.search.return_value = fake_search

            out_dir = os.path.join(tmp, "out")
            with patch("geoai.download.Client.open", return_value=fake_catalog):
                res = download_pc_stac_item(
                    "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/item_1?foo=bar",
                    bands=["B02", "B11"],
                    output_dir=out_dir,
                    show_progress=False,
                    merge_bands=True,
                )

            self.assertIn("merged", res)
            with rxr.open_rasterio(res["merged"]) as merged:
                self.assertEqual(merged.shape, (2, 8, 8))

            # Invalid traversal item ID in URL must raise ValueError before querying STAC
            with patch(
                "geoai.download.Client.open",
                side_effect=AssertionError("Client.open should not be called"),
            ):
                with self.assertRaises(ValueError):
                    download_pc_stac_item(
                        "https://planetarycomputer.microsoft.com/api/stac/v1/collections/col/items/..%2Fbad",
                        output_dir=out_dir,
                    )

    def test_utils_download_file_validation_root_zip_and_zip_bomb(self):
        from geoai.utils.download import download_file

        # Reject non-http(s) URL schemes
        with self.assertRaises(ValueError):
            download_file("file:///etc/passwd")

        with tempfile.TemporaryDirectory() as tmp:
            # Verify incomplete download raises IOError
            resp = MagicMock()
            resp.headers = {"content-length": "100"}
            resp.iter_content.return_value = [b"short"]
            out_bin = os.path.join(tmp, "trunc.bin")
            with patch(
                "geoai.utils.download.requests.get", return_value=resp
            ) as mock_get:
                with self.assertRaises(IOError):
                    download_file("https://example.com/trunc.bin", output_path=out_bin)
            self.assertEqual(mock_get.call_args.kwargs.get("timeout"), (30, 300))
            self.assertEqual(
                resp.iter_content.call_args.kwargs.get("chunk_size"), 65536
            )

            # Root './' entry in zip should succeed
            zip_root = os.path.join(tmp, "with_root.zip")
            with zipfile.ZipFile(zip_root, "w") as zf:
                zf.writestr("./", "")
                zf.writestr("hello.txt", "world")
            extracted = download_file(
                "https://example.com/with_root.zip", output_path=zip_root, unzip=True
            )
            self.assertTrue(os.path.isfile(os.path.join(extracted, "hello.txt")))

            # Zip bomb guard triggers when uncompressed size exceeds limit
            zip_big = os.path.join(tmp, "bomb.zip")
            with zipfile.ZipFile(zip_big, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("big.txt", "A" * 5000)
            with self.assertRaisesRegex(ValueError, "exceeds maximum allowed"):
                download_file(
                    "https://example.com/bomb.zip",
                    output_path=zip_big,
                    unzip=True,
                    max_uncompressed_bytes=1024,
                )
            self.assertFalse(os.path.exists(os.path.join(tmp, "bomb")))

            # Forged central-directory file_size that passes header check but
            # exceeds max_uncompressed_bytes during streaming must leave no
            # partial extracted files or staging directories behind.
            zip_forged = os.path.join(tmp, "forged.zip")
            with zipfile.ZipFile(
                zip_forged, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                zf.writestr("ok.txt", "small")
                zf.writestr("oversize.txt", "B" * 80000)

            orig_infolist = zipfile.ZipFile.infolist
            call_count = [0]

            def _forged_infolist(zf_self):
                import copy

                call_count[0] += 1
                infos = orig_infolist(zf_self)
                if call_count[0] == 1:
                    # First pass checks declared header sizes; simulate a forged
                    # central-directory file_size so extraction proceeds to the
                    # streaming byte-count guard.
                    forged = []
                    for inf in infos:
                        c = copy.copy(inf)
                        if c.filename == "oversize.txt":
                            c.file_size = 1
                        forged.append(c)
                    return forged
                return infos

            with patch.object(zipfile.ZipFile, "infolist", _forged_infolist):
                with self.assertRaisesRegex(
                    ValueError, "extracted size.*exceeds maximum allowed"
                ):
                    download_file(
                        "https://example.com/forged.zip",
                        output_path=zip_forged,
                        unzip=True,
                        max_uncompressed_bytes=1024,
                    )
            self.assertFalse(os.path.exists(os.path.join(tmp, "forged")))
            leftover_stage = [
                name for name in os.listdir(tmp) if name.startswith(".extract_")
            ]
            self.assertEqual(leftover_stage, [])

    def test_ftw_validates_zip_and_rejects_corrupt_archive(self):
        from geoai.ftw import download_ftw

        with tempfile.TemporaryDirectory() as tmp:
            # Pre-existing corrupt zip should trigger overwrite=True on download_file
            corrupt_zip = os.path.join(tmp, "luxembourg.zip")
            with open(corrupt_zip, "wb") as f:
                f.write(b"not a zip file")

            seen_overwrite = []

            def fake_bad_download(url, output_path=None, overwrite=False, unzip=False):
                seen_overwrite.append(overwrite)
                with open(output_path, "wb") as f:
                    f.write(b"still not a zip")
                return output_path

            with patch(
                "geoai.utils.download.download_file", side_effect=fake_bad_download
            ):
                with self.assertRaisesRegex(ValueError, "not a valid ZIP"):
                    download_ftw(countries=["luxembourg"], output_dir=tmp)

            self.assertEqual(seen_overwrite, [True])


# ---------------------------------------------------------------------------
# 8. geoai/pipeline.py
# ---------------------------------------------------------------------------


class TestPipelineFixesBatch3(unittest.TestCase):
    """Regression tests for geoai.pipeline fixes."""

    def test_raster_to_vector_step_relative_path_and_single_write(self):
        from geoai.pipeline import RasterToVectorStep

        with tempfile.TemporaryDirectory() as tmp:
            _write_tif(
                os.path.join(tmp, "mask.tif"),
                np.ones((8, 8), dtype=np.uint8),
            )
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                step = RasterToVectorStep(simplify_tolerance=0.5)
                with patch("geoai.utils.raster.raster_to_vector") as mock_r2v:
                    out = step.process({"output_path": "mask.tif"})
                self.assertEqual(out["vector_path"], os.path.join(".", "mask.geojson"))
                mock_r2v.assert_called_once_with(
                    "mask.tif",
                    output_path=os.path.join(".", "mask.geojson"),
                    simplify_tolerance=0.5,
                )
            finally:
                os.chdir(old_cwd)

    def test_onnx_and_canopy_steps_have_thread_locks(self):
        from geoai.pipeline import CanopyHeightStep, ONNXInferenceStep, Pipeline

        active = {"count": 0, "max_concurrent": 0}
        state_lock = threading.Lock()

        def tracked_predict(*args, **kwargs):
            with state_lock:
                active["count"] += 1
                active["max_concurrent"] = max(
                    active["max_concurrent"], active["count"]
                )
            time.sleep(0.02)
            with state_lock:
                active["count"] -= 1
            return {}

        fake_onnx = MagicMock()
        fake_onnx.predict.side_effect = tracked_predict

        with tempfile.TemporaryDirectory() as tmp:
            items = [
                {"input_path": os.path.join(tmp, f"i{i}.tif"), "output_dir": tmp}
                for i in range(4)
            ]
            with patch("geoai.onnx.ONNXGeoModel", return_value=fake_onnx):
                pipe = Pipeline(
                    steps=[ONNXInferenceStep(model_path="m.onnx")],
                    max_workers=4,
                    quiet=True,
                )
                res = pipe.run(items=items)
            self.assertEqual(len(res.completed), 4)
            self.assertEqual(active["max_concurrent"], 1)

            # CanopyHeightStep thread lock check
            active["count"] = 0
            active["max_concurrent"] = 0
            fake_canopy = MagicMock()
            fake_canopy.predict.side_effect = tracked_predict
            with patch("geoai.canopy.CanopyHeightEstimation", return_value=fake_canopy):
                pipe2 = Pipeline(
                    steps=[CanopyHeightStep(device="cpu")],
                    max_workers=4,
                    quiet=True,
                )
                res2 = pipe2.run(items=items)
            self.assertEqual(len(res2.completed), 4)
            self.assertEqual(active["max_concurrent"], 1)

    def test_semantic_segmentation_step_caches_model_once(self):
        from geoai.pipeline import Pipeline, SemanticSegmentationStep

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "model.pth")
            with open(ckpt, "wb") as f:
                f.write(b"fake")
            items = [
                {"input_path": os.path.join(tmp, f"img_{i}.tif"), "output_dir": tmp}
                for i in range(3)
            ]
            fake_model = MagicMock()

            with (
                patch(
                    "geoai.train._load_segmentation_model", return_value=fake_model
                ) as mock_load,
                patch(
                    "geoai.train._resolve_inference_normalization", return_value=None
                ),
                patch("geoai.train.semantic_inference_on_geotiff") as mock_infer,
            ):
                step = SemanticSegmentationStep(model_path=ckpt, device="cpu")
                pipe = Pipeline(steps=[step], max_workers=1, quiet=True)
                res = pipe.run(items=items)

            self.assertEqual(len(res.completed), 3)
            mock_load.assert_called_once()
            self.assertEqual(mock_infer.call_count, 3)

            # Non-cached fallback (non-existent local path) must run outside self._lock
            step_fallback = SemanticSegmentationStep(
                model_path=os.path.join(tmp, "remote_or_missing.pth"), device="cpu"
            )
            lock_was_free = []

            def _fake_fallback(**kwargs):
                acquired = step_fallback._lock.acquire(blocking=False)
                if acquired:
                    step_fallback._lock.release()
                lock_was_free.append(acquired)

            with patch(
                "geoai.train.semantic_segmentation", side_effect=_fake_fallback
            ) as mock_fb:
                step_fallback.process(
                    {
                        "input_path": os.path.join(tmp, "img_0.tif"),
                        "output_dir": tmp,
                    }
                )
            mock_fb.assert_called_once()
            self.assertEqual(lock_was_free, [True])

    def test_run_parallel_fail_fast_cancels_queued_and_waits_before_teardown(self):
        from concurrent.futures import Future
        from geoai.pipeline import Pipeline, PipelineStep

        events = []
        events_lock = threading.Lock()
        inflight_started = threading.Event()
        release_inflight = threading.Event()
        started_items = []
        shutdown_calls = []
        submitted_futures = {}

        class TrackingStep(PipelineStep):
            def __init__(self):
                super().__init__(name="track")

            def process(self, item):
                key = item["input_path"]
                with events_lock:
                    started_items.append(key)
                if key == "in_flight":
                    inflight_started.set()
                    release_inflight.wait(timeout=5.0)
                    with events_lock:
                        events.append("in_flight_end")
                    return item
                if key == "fast_fail":
                    inflight_started.wait(timeout=5.0)
                    raise RuntimeError("boom")
                return item

            def teardown(self):
                with events_lock:
                    events.append("teardown")

        class ControlledExecutor:
            def __init__(self, max_workers=2):
                self._threads = []

            def submit(self, fn, item):
                key = item["input_path"]
                fut = Future()
                submitted_futures[key] = fut
                if key in ("in_flight", "fast_fail"):

                    def _run():
                        if not fut.set_running_or_notify_cancel():
                            return
                        try:
                            fut.set_result(fn(item))
                        except Exception as exc:
                            fut.set_exception(exc)

                    t = threading.Thread(target=_run, daemon=True)
                    self._threads.append(t)
                    t.start()
                # Queued items intentionally remain pending until cancelled
                return fut

            def shutdown(self, wait=True, cancel_futures=False):
                shutdown_calls.append((wait, cancel_futures))
                if cancel_futures:
                    for fut in submitted_futures.values():
                        fut.cancel()
                release_inflight.set()
                if wait:
                    for t in self._threads:
                        t.join(timeout=5.0)

        pipe = Pipeline(
            steps=[TrackingStep()],
            max_workers=2,
            on_error="fail",
            quiet=True,
        )
        with patch("geoai.pipeline.ThreadPoolExecutor", ControlledExecutor):
            with self.assertRaises(RuntimeError):
                pipe.run(
                    items=[
                        {"input_path": "in_flight"},
                        {"input_path": "fast_fail"},
                        {"input_path": "queued_1"},
                        {"input_path": "queued_2"},
                    ]
                )
        # Queued items were cancelled deterministically and never started
        self.assertTrue(submitted_futures["queued_1"].cancelled())
        self.assertTrue(submitted_futures["queued_2"].cancelled())
        self.assertNotIn("queued_1", started_items)
        self.assertNotIn("queued_2", started_items)
        self.assertEqual(shutdown_calls, [(True, True)])
        # In-flight worker completed before teardown executed
        self.assertEqual(events, ["in_flight_end", "teardown"])

    def test_load_pipeline_empty_yaml_and_to_dict_fields(self):
        from geoai.pipeline import GlobStep, Pipeline, load_pipeline

        pipe = Pipeline(
            steps=[GlobStep()],
            name="cfg_test",
            checkpoint_dir="/tmp/ckpts",
            quiet=True,
        )
        d = pipe.to_dict()
        self.assertEqual(d["checkpoint_dir"], "/tmp/ckpts")
        self.assertTrue(d["quiet"])

        with tempfile.TemporaryDirectory() as tmp:
            empty_yaml = os.path.join(tmp, "empty.yaml")
            with open(empty_yaml, "w") as f:
                f.write("")
            with self.assertRaisesRegex(ValueError, "empty"):
                load_pipeline(empty_yaml)


# ---------------------------------------------------------------------------
# 9. geoai/__init__.py & geoai/utils/__init__.py
# ---------------------------------------------------------------------------


class TestInitAndLazyImports(unittest.TestCase):
    """Regression tests for geoai/__init__.py and geoai/utils/__init__.py."""

    def test_lazy_submodules_includes_all_symbol_map_modules_and_timeseries(self):
        import geoai

        for mod_name, _ in geoai._LAZY_SYMBOL_MAP.values():
            self.assertIn(mod_name, geoai._LAZY_SUBMODULES)

        # Timeseries exports present in geoai
        for sym in (
            "validate_temporal_stack",
            "create_temporal_composite",
            "detect_change",
            "calculate_temporal_statistics",
            "extract_dates_from_filenames",
            "sort_by_date",
        ):
            self.assertIn(sym, geoai._LAZY_SYMBOL_MAP)
            self.assertIn(sym, geoai.__all__)
            self.assertIn(sym, dir(geoai))

    def test_set_proj_lib_path_returns_bool_and_handles_missing_env(self):
        import geoai

        with tempfile.TemporaryDirectory() as empty_env:
            env_patch = {"CONDA_PREFIX": empty_env}
            with patch.dict(os.environ, env_patch, clear=False):
                saved_proj = os.environ.pop("PROJ_LIB", None)
                saved_gdal = os.environ.pop("GDAL_DATA", None)
                try:
                    res = geoai.set_proj_lib_path()
                    self.assertIsInstance(res, bool)
                    self.assertFalse(res)
                finally:
                    if saved_proj is not None:
                        os.environ["PROJ_LIB"] = saved_proj
                    if saved_gdal is not None:
                        os.environ["GDAL_DATA"] = saved_gdal

    def test_utils_init_dir_and_all_complete(self):
        import geoai.utils as utils

        utils_dir = dir(utils)
        for name in ("RasterMetadata", "read_raster_metadata", "clean_instance_mask"):
            self.assertIn(name, utils.__all__)
            self.assertIn(name, utils_dir)

        # Every lazy import in geoai.utils must appear in dir(geoai.utils) and __all__
        for name in utils._LAZY_IMPORTS:
            self.assertIn(name, utils_dir)
            self.assertIn(name, utils.__all__)


if __name__ == "__main__":
    unittest.main()
