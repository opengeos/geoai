"""Unit tests for Pansharpening QGIS Processing algorithms."""

from __future__ import annotations

import pytest

from geoai.core import processing_monitor as pm_core
from geoai.core.processing_monitor import ProcessingMonitor
from geoai.processing import (
    ALL_ALGORITHMS,
    GeoAIPansharpenAlgorithm,
    GeoAIPansharpenEvalAlgorithm,
)
from geoai.processing import algorithms as alg_mod


@pytest.fixture(autouse=True)
def isolated_monitor(monkeypatch):
    monitor = ProcessingMonitor()
    monkeypatch.setattr(pm_core, "_monitor", monitor)
    yield monitor


class _FakeRasterLayer:
    def __init__(self, source: str):
        self._source = source

    def name(self) -> str:
        return "layer"

    def source(self) -> str:
        return self._source


def test_pansharpen_algorithms_registered():
    assert GeoAIPansharpenAlgorithm in ALL_ALGORITHMS
    assert GeoAIPansharpenEvalAlgorithm in ALL_ALGORITHMS
    ps = GeoAIPansharpenAlgorithm()
    ev = GeoAIPansharpenEvalAlgorithm()
    assert ps.group() == "Pansharpening"
    assert ps.groupId() == "pansharpening"
    assert ev.group() == "Pansharpening"
    assert ev.groupId() == "pansharpening"


def test_pansharpen_build_task_and_validation(tmp_path):
    alg = GeoAIPansharpenAlgorithm()
    alg.initAlgorithm()
    ms = str(tmp_path / "ms.tif")
    pan = str(tmp_path / "pan.tif")
    out = str(tmp_path / "fused.tif")

    action, params = alg._build_task(
        {
            alg.MS: ms,
            alg.PAN: pan,
            alg.METHOD: 0,
            alg.BANDS: "1,2,3,4",
            alg.PAN_BAND: 1,
            alg.WEIGHTS: "landsat8_rgbn",
            alg.RESAMPLING: 1,
            alg.MATCH_HISTOGRAM: True,
            alg.WINDOW_SIZE: 0,
            alg.CLIP_RANGE: "0.0,1.0",
            alg.OUTPUT: out,
        },
        None,
    )
    assert action == "pansharpen_image"
    assert params["method"] == "gram_schmidt"
    assert params["resampling"] == "bilinear"
    assert params["bands"] == [1, 2, 3, 4]
    assert params["weights"] == "landsat8_rgbn"
    assert params["window_size"] is None
    assert params["clip_range"] == [0.0, 1.0]

    # IHS with 4 bands rejected.
    with pytest.raises(alg_mod.QgsProcessingException, match="exactly 3 bands"):
        alg._build_task(
            {
                alg.MS: ms,
                alg.PAN: pan,
                alg.METHOD: 2,  # ihs
                alg.BANDS: "1,2,3,4",
                alg.OUTPUT: out,
            },
            None,
        )

    # Collision with MS input rejected.
    with pytest.raises(alg_mod.QgsProcessingException):
        alg._build_task({alg.MS: ms, alg.PAN: pan, alg.OUTPUT: ms}, None)

    # Bad weights & clip range rejected (including non-finite values).
    for bad_w in ("0,0,0", "nan,1", "inf,1"):
        with pytest.raises(alg_mod.QgsProcessingException, match="WEIGHTS"):
            alg._build_task(
                {alg.MS: ms, alg.PAN: pan, alg.WEIGHTS: bad_w, alg.OUTPUT: out}, None
            )
    for bad_clip in ("2,1", "nan,1", "0,inf"):
        with pytest.raises(alg_mod.QgsProcessingException, match="CLIP_RANGE"):
            alg._build_task(
                {alg.MS: ms, alg.PAN: pan, alg.CLIP_RANGE: bad_clip, alg.OUTPUT: out},
                None,
            )


def test_pansharpen_eval_build_task_and_validation(tmp_path):
    alg = GeoAIPansharpenEvalAlgorithm()
    alg.initAlgorithm()
    fused = str(tmp_path / "fused.tif")
    ref = str(tmp_path / "ref.tif")
    out_json = str(tmp_path / "metrics.json")

    action, params = alg._build_task(
        {
            alg.FUSED: fused,
            alg.REFERENCE: ref,
            alg.RESOLUTION_RATIO: 2.0,
            alg.BANDS: "1,2,3",
            alg.DATA_RANGE: "1.0",
            alg.COMPUTE_SSIM: False,
            alg.OUTPUT_JSON: out_json,
        },
        None,
    )
    assert action == "evaluate_pansharpening"
    assert params["resolution_ratio"] == 2.0
    assert params["bands"] == [1, 2, 3]
    assert params["data_range"] == 1.0
    assert params["compute_ssim"] is False
    assert params["output_json"] == out_json

    with pytest.raises(alg_mod.QgsProcessingException, match="RESOLUTION_RATIO"):
        alg._build_task(
            {
                alg.FUSED: fused,
                alg.REFERENCE: ref,
                alg.RESOLUTION_RATIO: 0.0,
                alg.OUTPUT_JSON: out_json,
            },
            None,
        )
    for bad_dr in ("-1.0", "nan", "1e309"):
        with pytest.raises(alg_mod.QgsProcessingException, match="DATA_RANGE"):
            alg._build_task(
                {
                    alg.FUSED: fused,
                    alg.REFERENCE: ref,
                    alg.DATA_RANGE: bad_dr,
                    alg.OUTPUT_JSON: out_json,
                },
                None,
            )
