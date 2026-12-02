"""Tests for spatial_train_val_test_split(method="quadrant") on wide and tall tile layouts."""

import unittest

from geoai.utils.training import spatial_train_val_test_split

RATIOS = [
    (0.7, 0.15, 0.15),
    (0.8, 0.1, 0.1),
    (0.9, 0.05, 0.05),
    (0.6, 0.2, 0.2),
    (0.7, 0.05, 0.25),
    (0.8, 0.2, 0.0),
    (0.95, 0.0, 0.05),
]


def _tiles(n, tall):
    """n non-overlapping 100 m tiles in one row (wide) or one column (tall)."""
    tiles = []
    for i in range(n):
        x0, y0 = (0.0, i * 100.0) if tall else (i * 100.0, 0.0)
        tiles.append(
            {
                "path": f"tile_{i}.tif",
                "bounds": (x0, y0, x0 + 100.0, y0 + 100.0),
                "crs": "EPSG:32610",
            }
        )
    return tiles


def _counts(result):
    return {k: len(result[k]) for k in ("train", "val", "test", "excluded")}


class TestQuadrantSplitLayouts(unittest.TestCase):
    def test_two_stacked_tiles_keep_an_evaluation_tile(self):
        """A north-south pair must not put every tile in train."""
        res = spatial_train_val_test_split(
            _tiles(2, tall=True), split_ratios=(0.8, 0.1, 0.1), method="quadrant"
        )
        self.assertEqual(len(res["train"]), 1)
        self.assertEqual(len(res["val"]) + len(res["test"]), 1)

    def test_tall_layout_matches_wide_layout(self):
        """Rotating the same row of tiles by 90 degrees must not change split sizes."""
        for n in range(2, 13):
            for ratios in RATIOS:
                with self.subTest(n=n, ratios=ratios):
                    wide = spatial_train_val_test_split(
                        _tiles(n, tall=False), split_ratios=ratios, method="quadrant"
                    )
                    tall = spatial_train_val_test_split(
                        _tiles(n, tall=True), split_ratios=ratios, method="quadrant"
                    )
                    self.assertEqual(_counts(tall), _counts(wide))

    def test_evaluation_tiles_are_kept_in_both_layouts(self):
        """Train never takes every tile when val or test is requested, and the rest
        is shared between val and test when both are requested and >= 2 tiles remain."""
        for tall in (False, True):
            for n in range(2, 13):
                for r_train, r_val, r_test in RATIOS:
                    with self.subTest(tall=tall, n=n, ratios=(r_train, r_val, r_test)):
                        res = spatial_train_val_test_split(
                            _tiles(n, tall=tall),
                            split_ratios=(r_train, r_val, r_test),
                            method="quadrant",
                        )
                        n_train, n_val, n_test = (
                            len(res["train"]),
                            len(res["val"]),
                            len(res["test"]),
                        )
                        self.assertGreater(n_train, 0)
                        self.assertGreater(n_val + n_test, 0)
                        if r_val > 0 and r_test > 0 and n - n_train >= 2:
                            self.assertGreater(n_val, 0)
                            self.assertGreater(n_test, 0)
                        if r_val == 0:
                            self.assertEqual(n_val, 0)
                        if r_test == 0:
                            self.assertEqual(n_test, 0)

    def test_tall_layout_train_is_the_southern_band(self):
        """The fix keeps the band layout: train south, then val, then test to the north."""
        res = spatial_train_val_test_split(
            _tiles(10, tall=True), split_ratios=(0.6, 0.2, 0.2), method="quadrant"
        )
        order = [int(p.split("_")[1].split(".")[0]) for p in res["train"]]
        order_val = [int(p.split("_")[1].split(".")[0]) for p in res["val"]]
        order_test = [int(p.split("_")[1].split(".")[0]) for p in res["test"]]
        self.assertLess(max(order), min(order_val))
        self.assertLess(max(order_val), min(order_test))


if __name__ == "__main__":
    unittest.main()
