"""Unit tests for SAR and Temporal Gap-Fill QGIS Processing algorithms."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from geoai.core import processing_monitor as pm_core
from geoai.core.processing_monitor import ProcessingMonitor, TaskStatus
from geoai.processing import (
    ALL_ALGORITHMS,
    GeoAISARFloodDetectionAlgorithm,
    GeoAISARIndicesAlgorithm,
    GeoAISARSpeckleFilterAlgorithm,
    GeoAITemporalGapFillAlgorithm,
)
from geoai.processing import algorithms as alg_mod


@pytest.fixture(autouse=True)
def isolated_monitor(monkeypatch):
    monitor = ProcessingMonitor()
    monkeypatch.setattr(pm_core, "_monitor", monitor)
    yield monitor


class _FakeFeedback:
    def __init__(self):
        self.infos: list[str] = []
        self.progress_values: list[float] = []

    def isCanceled(self) -> bool:
        return False

    def cancel(self) -> None:
        pass

    def pushInfo(self, text: str) -> None:
        self.infos.append(text)

    def setProgress(self, value: float) -> None:
        self.progress_values.append(float(value))


class _FakeRasterLayer:
    """Raster layer whose CRS may differ from the one stored in its file."""

    def __init__(self, source: str, crs: str = "EPSG:32648"):
        self._source = source
        self._crs = crs

    def name(self) -> str:
        return "scene"

    def source(self) -> str:
        return self._source

    def crs(self) -> str:
        return self._crs

    def dataProvider(self) -> SimpleNamespace:
        return SimpleNamespace(name=lambda: "gdal", crs=lambda: "EPSG:32648")


def test_sar_speckle_filter_algorithm_validation_and_dispatch(
    monkeypatch, isolated_monitor, tmp_path
):
    assert GeoAISARSpeckleFilterAlgorithm in ALL_ALGORITHMS
    alg = GeoAISARSpeckleFilterAlgorithm()
    alg.initAlgorithm()
    in_tif = str(tmp_path / "s1.tif")
    out_tif = str(tmp_path / "s1_filt.tif")

    with pytest.raises(alg_mod.QgsProcessingException, match="odd integer"):
        alg._build_task({"INPUT": in_tif, "WINDOW_SIZE": 4, "OUTPUT": out_tif}, None)
    with pytest.raises(alg_mod.QgsProcessingException, match="overwrite an input"):
        alg._build_task({"INPUT": in_tif, "OUTPUT": in_tif}, None)

    captured = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        captured["action"] = action
        captured["params"] = params
        captured["task_id"] = task_id
        return {"output_path": params["output_path"]}

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    res = alg.processAlgorithm(
        {
            "INPUT": in_tif,
            "METHOD": 1,  # refined_lee
            "WINDOW_SIZE": 5,
            "ENL": 4.4,
            "IS_DB": True,
            "BAND": 1,
            "OUTPUT": out_tif,
        },
        None,
        _FakeFeedback(),
    )
    assert res == {"OUTPUT": out_tif}
    assert captured["action"] == "sar_speckle_filter"
    assert captured["params"]["method"] == "refined_lee"
    assert captured["params"]["enl"] == 4.4
    assert captured["params"]["is_db"] is True
    assert isolated_monitor.get(captured["task_id"]).status == TaskStatus.COMPLETED


def test_sar_indices_algorithm_dispatch(monkeypatch, tmp_path):
    assert GeoAISARIndicesAlgorithm in ALL_ALGORITHMS
    alg = GeoAISARIndicesAlgorithm()
    alg.initAlgorithm()
    vv = str(tmp_path / "vv.tif")
    vh = str(tmp_path / "vh.tif")
    out = str(tmp_path / "rvi.tif")

    captured = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        captured["action"] = action
        captured["params"] = params
        return {"output_path": params["output_path"]}

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    res = alg.processAlgorithm(
        {
            "INPUT_VV": vv,
            "INPUT_VH": vh,
            "INDEX": 3,  # rvi
            "IS_DB": False,
            "OUTPUT": out,
        },
        None,
        _FakeFeedback(),
    )
    assert res == {"OUTPUT": out}
    assert captured["action"] == "sar_indices"
    assert captured["params"]["index"] == "rvi"
    assert captured["params"]["vh_path"] == vh


def test_sar_flood_detection_algorithm_dispatch(monkeypatch, tmp_path):
    assert GeoAISARFloodDetectionAlgorithm in ALL_ALGORITHMS
    alg = GeoAISARFloodDetectionAlgorithm()
    alg.initAlgorithm()
    dur = str(tmp_path / "dur.tif")
    pre1 = _FakeRasterLayer(str(tmp_path / "pre1.tif"))
    pre2 = str(tmp_path / "pre2.tif")
    out_r = str(tmp_path / "flood.tif")
    out_v = str(tmp_path / "flood.gpkg")

    with pytest.raises(alg_mod.QgsProcessingException, match="overwrite an input"):
        alg._build_task({"DURING_FLOOD": dur, "OUTPUT": dur}, None)

    captured = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        captured["action"] = action
        captured["params"] = params
        return {
            "output_path": params["output_path"],
            "vector_output_path": params["vector_output_path"],
        }

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    res = alg.processAlgorithm(
        {
            "DURING_FLOOD": dur,
            "PRE_FLOOD": [pre1, pre2],
            "METHOD": 2,  # tiled_otsu
            "DUAL_POL_MODE": 1,  # union
            "THRESHOLD": "-16.5",
            "GROW_THRESHOLD": "-13.0",
            "VH_THRESHOLD": "-22.5",
            "VH_GROW_THRESHOLD": "-19.0",
            "EXCLUDE_DEM_NODATA": False,
            "NODATA": "-9999",
            "DOUBLE_BOUNCE_DB": "3.0",
            "MAX_HOLE_PIXELS": 12,
            "SPECKLE_METHOD": 4,  # none
            "OUTPUT": out_r,
            "OUTPUT_VECTOR": out_v,
        },
        None,
        _FakeFeedback(),
    )
    assert res == {"OUTPUT": out_r, "OUTPUT_VECTOR": out_v}
    assert captured["action"] == "sar_flood_detection"
    assert captured["params"]["method"] == "tiled_otsu"
    assert captured["params"]["dual_pol_mode"] == "union"
    assert captured["params"]["pre_flood_path"] == [str(tmp_path / "pre1.tif"), pre2]
    assert captured["params"]["speckle_method"] is None
    assert captured["params"]["double_bounce_db"] == 3.0
    assert captured["params"]["vh_threshold"] == -22.5
    assert captured["params"]["vh_grow_threshold"] == -19.0
    assert captured["params"]["exclude_dem_nodata"] is False
    assert captured["params"]["nodata"] == -9999.0


def test_temporal_gap_fill_algorithm_validation_and_dispatch(monkeypatch, tmp_path):
    assert GeoAITemporalGapFillAlgorithm in ALL_ALGORITHMS
    alg = GeoAITemporalGapFillAlgorithm()
    alg.initAlgorithm()
    t1 = str(tmp_path / "s2_20240301.tif")
    t2 = str(tmp_path / "s2_20240311.tif")
    m1 = str(tmp_path / "m1.tif")
    out_dir = str(tmp_path / "filled")

    # The worker function supports only these methods
    assert alg.METHODS == ["linear", "nearest"]
    with pytest.raises(alg_mod.QgsProcessingException, match="at least 2"):
        alg._build_task({"INPUTS": [t1], "OUTPUT_DIR": out_dir}, None)
    with pytest.raises(alg_mod.QgsProcessingException, match="CLOUD_MASKS count"):
        alg._build_task(
            {"INPUTS": [t1, t2], "CLOUD_MASKS": [m1], "OUTPUT_DIR": out_dir}, None
        )
    with pytest.raises(alg_mod.QgsProcessingException, match="DATES count"):
        alg._build_task(
            {"INPUTS": [t1, t2], "DATES": "2024-03-01", "OUTPUT_DIR": out_dir}, None
        )

    captured = {}

    def fake_run(
        action, params, progress_callback=None, cancel_event=None, task_id=None
    ):
        captured["action"] = action
        captured["params"] = params
        return {"output_dir": params["output_dir"]}

    monkeypatch.setattr(alg_mod, "run_geoai_task", fake_run)
    res = alg.processAlgorithm(
        {
            "INPUTS": [t1, t2],
            "METHOD": 0,
            "BANDS": "1, 2, 3",
            "DATES": "2024-03-01, 2024-03-11",
            "MAX_GAP_DAYS": "30",
            "OUTPUT_DIR": out_dir,
        },
        None,
        _FakeFeedback(),
    )
    assert res == {"OUTPUT_DIR": out_dir}
    assert captured["action"] == "interpolate_temporal_stack"
    assert captured["params"]["bands"] == [1, 2, 3]
    assert captured["params"]["dates"] == ["2024-03-01", "2024-03-11"]
    assert captured["params"]["max_gap_days"] == 30.0


@pytest.mark.parametrize(
    ("algorithm", "name", "as_list"),
    [
        (GeoAISARSpeckleFilterAlgorithm, "INPUT", False),
        (GeoAISARIndicesAlgorithm, "INPUT_VV", False),
        (GeoAISARIndicesAlgorithm, "INPUT_VH", False),
        (GeoAISARFloodDetectionAlgorithm, "DURING_FLOOD", False),
        (GeoAISARFloodDetectionAlgorithm, "PRE_FLOOD", True),
        (GeoAISARFloodDetectionAlgorithm, "DEM", False),
        (GeoAITemporalGapFillAlgorithm, "INPUTS", True),
        (GeoAITemporalGapFillAlgorithm, "CLOUD_MASKS", True),
    ],
)
def test_raster_inputs_with_qgis_only_crs_are_rejected(
    tmp_path, algorithm, name, as_list
):
    """The worker reads the file, so a CRS set only in QGIS would be lost."""
    alg = algorithm()
    alg.initAlgorithm()
    first, second = str(tmp_path / "a.tif"), str(tmp_path / "b.tif")
    parameters = {
        "INPUT": first,
        "INPUT_VV": first,
        "DURING_FLOOD": first,
        "INPUTS": [first, second],
        "OUTPUT": str(tmp_path / "out.tif"),
        "OUTPUT_DIR": str(tmp_path / "out"),
    }
    alg._build_task(parameters, None)
    layer = _FakeRasterLayer(second, crs="EPSG:4326")
    parameters[name] = [layer] if as_list else layer
    with pytest.raises(alg_mod.QgsProcessingException, match="set only in QGIS"):
        alg._build_task(parameters, None)
