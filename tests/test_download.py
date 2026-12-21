#!/usr/bin/env python

"""Tests for `geoai.download` module."""

import os
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import geopandas as gpd
from shapely.geometry import Point

from geoai import download


class TestDownloadModule(unittest.TestCase):
    """Tests for download module."""

    def test_module_imports(self):
        """Test that download module imports correctly."""
        self.assertTrue(hasattr(download, "__name__"))

    def test_download_functions_exist(self):
        """Test that key download functions exist."""
        expected_functions = [
            "download_naip",
            "download_overture_buildings",
            "pc_stac_search",
            "pc_collection_list",
        ]

        for func_name in expected_functions:
            self.assertTrue(
                hasattr(download, func_name),
                f"Function {func_name} not found in download module",
            )

    @patch("geoai.download.Client.open")
    def test_download_function_with_mock(self, mock_client_open):
        """Test pc_collection_list with a mocked STAC client."""
        mock_catalog = MagicMock()
        mock_catalog.get_collections.return_value = []
        mock_client_open.return_value = mock_catalog

        self.assertTrue(hasattr(download, "pc_collection_list"))
        result = download.pc_collection_list()
        mock_client_open.assert_called_once()
        mock_catalog.get_collections.assert_called_once()
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 0)

    def test_download_naip_signature(self):
        """Test that download_naip function has expected signature."""
        self.assertTrue(hasattr(download, "download_naip"))
        func = getattr(download, "download_naip")
        self.assertTrue(callable(func))

    def test_stac_search_signature(self):
        """Test that pc_stac_search function has expected signature."""
        self.assertTrue(hasattr(download, "pc_stac_search"))
        func = getattr(download, "pc_stac_search")
        self.assertTrue(callable(func))

    def test_download_naip_has_bbox_param(self):
        """Test that download_naip accepts a bbox parameter."""
        import inspect

        self.assertTrue(hasattr(download, "download_naip"))
        sig = inspect.signature(download.download_naip)
        self.assertIn("bbox", sig.parameters)

    def test_pc_stac_search_has_bbox_param(self):
        """Test that pc_stac_search accepts a bbox parameter."""
        import inspect

        self.assertTrue(hasattr(download, "pc_stac_search"))
        sig = inspect.signature(download.pc_stac_search)
        self.assertIn("bbox", sig.parameters)

    def test_download_overture_buildings_callable(self):
        """Test that download_overture_buildings is callable."""
        self.assertTrue(hasattr(download, "download_overture_buildings"))
        self.assertTrue(callable(download.download_overture_buildings))

    def test_download_overture_buildings_signature(self):
        """Test that download_overture_buildings has expected parameters."""
        import inspect

        self.assertTrue(hasattr(download, "download_overture_buildings"))
        sig = inspect.signature(download.download_overture_buildings)
        self.assertIn("bbox", sig.parameters)

    def test_additional_functions_exist(self):
        """Test that additional download functions exist."""
        additional_functions = [
            "pc_stac_download",
            "pc_item_asset_list",
            "download_with_progress",
        ]
        for func_name in additional_functions:
            self.assertTrue(
                hasattr(download, func_name),
                f"{func_name} not found in download module",
            )
            self.assertTrue(
                callable(getattr(download, func_name)),
                f"{func_name} is not callable",
            )

    @patch("geoai.download.Client.open")
    def test_pc_collection_list_returns_result(self, mock_client_open):
        """Test that pc_collection_list parses fixture collections offline."""
        mock_catalog = MagicMock()
        mock_catalog.get_collections.return_value = [
            types.SimpleNamespace(
                id="sentinel-2-l2a",
                title="Sentinel-2 L2A",
                description="Sentinel-2 Level-2A surface reflectance",
            ),
            types.SimpleNamespace(
                id="landsat-c2-l2",
                title="Landsat C2 L2",
                description="Landsat Collection 2 Level-2 science products",
            ),
        ]
        mock_client_open.return_value = mock_catalog

        self.assertTrue(hasattr(download, "pc_collection_list"))
        result = download.pc_collection_list()
        mock_client_open.assert_called_once()
        mock_catalog.get_collections.assert_called_once()
        self.assertIsNotNone(result)
        self.assertEqual(list(result["id"]), ["landsat-c2-l2", "sentinel-2-l2a"])
        self.assertEqual(list(result["title"]), ["Landsat C2 L2", "Sentinel-2 L2A"])


class TestDownloadFileUnzip(unittest.TestCase):
    """Tests for download_file ZIP extraction behavior."""

    def _make_zip(self, tmp_dir, members):
        """Create a zip file with the given member paths and return its path."""
        import zipfile

        zip_path = os.path.join(tmp_dir, "archive.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            for name in members:
                zf.writestr(name, f"content of {name}")
        return zip_path

    def test_single_top_level_folder_no_extra_nesting(self):
        """Single top-level folder in zip should not create a wrapper dir."""
        import tempfile

        from geoai.utils.download import download_file

        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = self._make_zip(
                tmp_dir,
                ["data/a.txt", "data/sub/b.txt"],
            )
            result = download_file("http://fake", output_path=zip_path, unzip=True)
            self.assertEqual(result, os.path.join(tmp_dir, "data"))
            self.assertTrue(os.path.isdir(result))
            self.assertTrue(os.path.isfile(os.path.join(result, "a.txt")))
            self.assertTrue(os.path.isfile(os.path.join(result, "sub", "b.txt")))

    def test_multiple_top_level_entries_creates_wrapper(self):
        """Multiple top-level entries should extract into a wrapper dir."""
        import tempfile

        from geoai.utils.download import download_file

        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = self._make_zip(
                tmp_dir,
                ["a.txt", "b.txt"],
            )
            result = download_file("http://fake", output_path=zip_path, unzip=True)
            # Should create wrapper dir named after zip stem
            expected = os.path.join(tmp_dir, "archive")
            self.assertEqual(result, expected)
            self.assertTrue(os.path.isdir(result))
            self.assertTrue(os.path.isfile(os.path.join(result, "a.txt")))
            self.assertTrue(os.path.isfile(os.path.join(result, "b.txt")))

    def test_single_top_level_file_creates_wrapper(self):
        """A single top-level file (not folder) should still use wrapper dir."""
        import tempfile

        from geoai.utils.download import download_file

        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = self._make_zip(tmp_dir, ["readme.txt"])
            result = download_file("http://fake", output_path=zip_path, unzip=True)
            expected = os.path.join(tmp_dir, "archive")
            self.assertEqual(result, expected)
            self.assertTrue(os.path.isfile(os.path.join(result, "readme.txt")))

    def test_overwrite_false_skips_existing(self):
        """When extract dir exists and overwrite=False, skip extraction."""
        import tempfile

        from geoai.utils.download import download_file

        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = self._make_zip(
                tmp_dir,
                ["data/a.txt"],
            )
            # Pre-create the target dir
            target = os.path.join(tmp_dir, "data")
            os.makedirs(target, exist_ok=True)
            result = download_file(
                "http://fake", output_path=zip_path, unzip=True, overwrite=False
            )
            self.assertEqual(result, target)
            # a.txt should NOT exist because extraction was skipped
            self.assertFalse(os.path.isfile(os.path.join(target, "a.txt")))

    def test_zip_slip_raises_error(self):
        """Zip members with path traversal should raise ValueError."""
        import tempfile
        import zipfile

        from geoai.utils.download import download_file

        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = os.path.join(tmp_dir, "evil.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("../escape.txt", "malicious")
            with self.assertRaises(ValueError):
                download_file("http://fake", output_path=zip_path, unzip=True)


class TestOvertureParquetOutput(unittest.TestCase):
    """Tests for the output format of download_overture_buildings."""

    def test_parquet_extensions_write_geoparquet(self):
        gdf = gpd.GeoDataFrame(geometry=[Point(0, 0)])
        core = types.SimpleNamespace(geodataframe=lambda *a, **k: gdf.copy())
        modules = {
            "overturemaps": types.SimpleNamespace(core=core),
            "overturemaps.core": core,
        }

        with patch.dict("sys.modules", modules), tempfile.TemporaryDirectory() as d:
            for name in ("a.parquet", "b.pq", "c.geoparquet", "d.GeoParquet"):
                with self.subTest(name=name):
                    path = os.path.join(d, name)
                    download.download_overture_buildings(bbox=(0, 0, 1, 1), output=path)
                    self.assertTrue(os.path.isfile(path))
                    self.assertEqual(len(gpd.read_parquet(path)), 1)


if __name__ == "__main__":
    unittest.main()
