"""Tests for geoai-mcp-server runtime primitives, async jobs, resources, Overture, and pipeline tools."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from geoai_mcp_server.config import GeoAIConfig
from geoai_mcp_server.runtime import (
    AsyncJobManager,
    GPUConcurrencyGate,
    JOB_CANCELLED,
    JOB_CANCELLING,
    JOB_COMPLETED,
    JOB_FAILED,
    ModelCache,
    validate_auto_segment_input,
    validate_download_imagery_input,
    validate_prepare_training_data_input,
    validate_segment_objects_input,
)
from geoai_mcp_server.utils.error_handling import InputValidationError


class TestModelCache:
    """Tests for bounded thread-safe LRU ModelCache."""

    def test_lru_eviction_and_memory_release(self):
        cache = ModelCache(max_size=2)
        with patch("geoai_mcp_server.runtime._release_model_memory") as mock_release:
            cache.put("m1", {"id": 1})
            cache.put("m2", {"id": 2})
            # Touch m1 so m2 becomes least recently used
            assert cache.get("m1") == {"id": 1}
            evicted = cache.put("m3", {"id": 3})

            assert evicted == ["m2"]
            assert "m1" in cache
            assert "m3" in cache
            assert "m2" not in cache
            mock_release.assert_called_once()

            info = cache.info()
            assert info["max_size"] == 2
            assert info["current_size"] == 2
            assert info["hits"] == 1
            assert info["evictions"] == 1

    def test_get_or_load_and_resize_and_clear(self):
        cache = ModelCache(max_size=3)
        calls = {"n": 0}

        def _loader():
            calls["n"] += 1
            return f"loaded_{calls['n']}"

        assert cache.get_or_load("k1", _loader) == "loaded_1"
        assert cache.get_or_load("k1", _loader) == "loaded_1"
        assert calls["n"] == 1

        cache.put("k2", "v2")
        cache.put("k3", "v3")
        evicted = cache.set_max_size(1)
        assert len(evicted) == 2
        assert len(cache) == 1

        cleared = cache.clear()
        assert cleared == 1
        assert len(cache) == 0

    def test_concurrent_same_key_loads_deduplicated_and_failure_retriable(self):
        cache = ModelCache(max_size=4)
        load_calls = {"k1": 0, "flaky": 0}
        barrier = threading.Barrier(2)

        def _slow_loader():
            load_calls["k1"] += 1
            time.sleep(0.05)
            return {"obj": "shared"}

        results: list[dict] = []

        def _worker():
            barrier.wait()
            results.append(cache.get_or_load("k1", _slow_loader))

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert load_calls["k1"] == 1
        assert len(results) == 2 and results[0] is results[1]

        def _flaky_loader():
            load_calls["flaky"] += 1
            if load_calls["flaky"] == 1:
                raise RuntimeError("transient load error")
            return "recovered"

        with pytest.raises(RuntimeError, match="transient"):
            cache.get_or_load("flaky", _flaky_loader)
        assert cache.get_or_load("flaky", _flaky_loader) == "recovered"
        assert load_calls["flaky"] == 2


class TestGPUConcurrencyGate:
    """Tests for GPUConcurrencyGate semaphore enforcement."""

    def test_enforces_max_concurrent_limit(self):
        gate = GPUConcurrencyGate(max_concurrent=1)
        observed_peaks: list[int] = []

        async def _run():
            async def _worker():
                async with gate:
                    observed_peaks.append(gate.active_count)
                    await asyncio.sleep(0.03)

            await asyncio.gather(_worker(), _worker(), _worker())

        asyncio.run(_run())
        assert observed_peaks == [1, 1, 1]
        assert gate.active_count == 0
        assert gate.status()["max_concurrent"] == 1

    def test_allows_configured_parallelism(self):
        gate = GPUConcurrencyGate(max_concurrent=2)
        max_seen = {"peak": 0}

        async def _run():
            async def _worker():
                async with gate:
                    max_seen["peak"] = max(max_seen["peak"], gate.active_count)
                    await asyncio.sleep(0.04)

            await asyncio.gather(_worker(), _worker(), _worker())

        asyncio.run(_run())
        assert max_seen["peak"] == 2

    def test_resize_preserves_waiters_and_enforces_lowered_limit(self):
        gate = GPUConcurrencyGate(max_concurrent=1)

        async def _run():
            entered = asyncio.Event()
            release_first = asyncio.Event()
            waiter_entered = asyncio.Event()

            async def _first():
                async with gate:
                    entered.set()
                    await release_first.wait()

            async def _second():
                async with gate:
                    waiter_entered.set()

            t1 = asyncio.create_task(_first())
            await entered.wait()
            t2 = asyncio.create_task(_second())
            await asyncio.sleep(0.02)
            assert not waiter_entered.is_set()

            # Raising limit while t2 is waiting must wake t2 immediately without stranding it
            gate.set_max_concurrent(2)
            await asyncio.wait_for(waiter_entered.wait(), timeout=1.0)

            # Lowering limit back to 1 while t1 still holds slot must block t3 until t1 finishes
            gate.set_max_concurrent(1)
            t3_entered = asyncio.Event()

            async def _third():
                async with gate:
                    t3_entered.set()

            t3 = asyncio.create_task(_third())
            await asyncio.sleep(0.02)
            assert not t3_entered.is_set()
            release_first.set()
            await asyncio.gather(t1, t2, t3)
            assert t3_entered.is_set()
            assert gate.active_count == 0

        asyncio.run(_run())

    def test_gpu_permit_held_until_worker_exits_after_timeout(
        self, temp_input_dir, temp_output_dir
    ):
        from geoai_mcp_server.server import _run_gpu_blocking, gpu_gate
        from geoai_mcp_server.utils.error_handling import OperationTimeoutError

        worker_done = threading.Event()
        allow_exit = threading.Event()
        overlap_detected = {"val": False}
        active_workers = {"n": 0}
        lock = threading.Lock()

        def _slow_worker():
            with lock:
                active_workers["n"] += 1
                if active_workers["n"] > 1:
                    overlap_detected["val"] = True
            try:
                allow_exit.wait(timeout=2.0)
                return "done"
            finally:
                with lock:
                    active_workers["n"] -= 1
                worker_done.set()

        def _second_worker():
            with lock:
                active_workers["n"] += 1
                if active_workers["n"] > 1:
                    overlap_detected["val"] = True
            try:
                return "second"
            finally:
                with lock:
                    active_workers["n"] -= 1

        cfg = GeoAIConfig(
            input_dir=temp_input_dir,
            output_dir=temp_output_dir,
            timeout=1,
            max_concurrent_gpu=1,
            device="cpu",
        )
        cfg.timeout = 0.05  # short timeout for fast unit test

        async def _run():
            with patch("geoai_mcp_server.server.config", cfg):
                with pytest.raises(OperationTimeoutError):
                    await _run_gpu_blocking(_slow_worker)

                # Permit must still be held while _slow_worker is still running
                assert gpu_gate.active_count == 1
                t2 = asyncio.create_task(_run_gpu_blocking(_second_worker))
                await asyncio.sleep(0.03)
                assert not t2.done()

                allow_exit.set()
                worker_done.wait(timeout=2.0)
                res2 = await asyncio.wait_for(t2, timeout=2.0)
                assert res2 == "second"
                assert gpu_gate.active_count == 0

        asyncio.run(_run())
        assert overlap_detected["val"] is False


class TestAsyncJobManager:
    """Tests for AsyncJobManager lifecycle (submit, progress, complete, fail, cancel)."""

    def test_submit_progress_and_complete(self):
        mgr = AsyncJobManager()

        async def _run():
            async def _task(progress_cb):
                progress_cb(40.0, "Halfway")
                await asyncio.sleep(0.01)
                progress_cb(90.0, "Almost done")
                return {"success": True, "message": "Done!", "output_files": ["a.tif"]}

            submitted = mgr.submit_job("demo_tool", {"x": 1}, _task)
            job_id = submitted["job_id"]
            assert submitted["status"] == "queued"

            for _ in range(50):
                status = mgr.get_job_status(job_id)
                if status["status"] == JOB_COMPLETED:
                    break
                await asyncio.sleep(0.01)

            final = mgr.get_job_status(job_id)
            assert final["status"] == JOB_COMPLETED
            assert final["progress"] == 100.0
            assert final["result"]["output_files"] == ["a.tif"]
            assert len(mgr.list_jobs()) == 1

        asyncio.run(_run())

    def test_job_failure_and_cancellation(self):
        mgr = AsyncJobManager()

        async def _run():
            async def _failing():
                await asyncio.sleep(0.01)
                raise RuntimeError("boom")

            fail_job = mgr.submit_job("fail_tool", {}, _failing)
            for _ in range(50):
                st = mgr.get_job_status(fail_job["job_id"])
                if st["status"] == JOB_FAILED:
                    break
                await asyncio.sleep(0.01)
            assert mgr.get_job_status(fail_job["job_id"])["error"] == "boom"

            async def _slow():
                await asyncio.sleep(10)
                return {"ok": True}

            slow_job = mgr.submit_job("slow_tool", {}, _slow)
            await asyncio.sleep(0.01)
            cancel_res = mgr.cancel_job(slow_job["job_id"])
            assert cancel_res["success"] is True
            assert cancel_res["status"] == JOB_CANCELLING
            assert cancel_res["cancellation_confirmed"] is False
            await asyncio.sleep(0.02)
            assert mgr.get_job_status(slow_job["job_id"])["status"] == JOB_CANCELLED

        asyncio.run(_run())

    def test_failed_tool_result_cleanup_error_and_history_trim(self):
        mgr = AsyncJobManager(max_history=2)

        async def _run():
            async def _soft_fail():
                return {
                    "success": False,
                    "message": "Image not found",
                    "output_files": [],
                }

            j_soft = mgr.submit_job("auto_segment_image", {}, _soft_fail)
            for _ in range(50):
                st = mgr.get_job_status(j_soft["job_id"])
                if st["status"] == JOB_FAILED:
                    break
                await asyncio.sleep(0.01)
            st = mgr.get_job_status(j_soft["job_id"])
            assert st["status"] == JOB_FAILED
            assert st["error"] == "Image not found"
            assert st["result"]["success"] is False

            # Cleanup error during cancellation must not overwrite cancelled state
            async def _cancel_raises_in_finally():
                try:
                    await asyncio.sleep(5)
                finally:
                    raise RuntimeError("cleanup boom")

            j_cleanup = mgr.submit_job("cleanup_tool", {}, _cancel_raises_in_finally)
            await asyncio.sleep(0.01)
            mgr.cancel_job(j_cleanup["job_id"])
            await asyncio.sleep(0.02)
            assert mgr.get_job_status(j_cleanup["job_id"])["status"] == JOB_CANCELLED

            # History trims on terminal transitions to retain at most max_history=2 finished jobs
            async def _ok():
                return {"success": True, "message": "ok"}

            for idx in range(4):
                mgr.submit_job(f"ok_{idx}", {}, _ok)
            await asyncio.sleep(0.05)
            assert len(mgr.list_jobs(limit=50)) <= 2

        asyncio.run(_run())


class TestSchemaValidationHelpers:
    """Tests for wired Pydantic input schema validation helpers."""

    def test_validation_helpers_accept_valid_and_reject_invalid(self):
        seg = validate_segment_objects_input(
            image_path="a.tif", prompts=["building"], confidence_threshold=0.5
        )
        assert seg.prompts == ["building"]

        with pytest.raises(InputValidationError):
            validate_segment_objects_input(image_path="a.tif", prompts=[])

        auto = validate_auto_segment_input(image_path="a.tif", min_object_size=50)
        assert auto.min_object_size == 50

        dl = validate_download_imagery_input(
            min_lon=-122.5,
            min_lat=37.7,
            max_lon=-122.4,
            max_lat=37.8,
            data_source="naip",
        )
        assert dl.bbox.to_tuple() == (-122.5, 37.7, -122.4, 37.8)

        with pytest.raises(InputValidationError):
            validate_download_imagery_input(
                min_lon=-122.4,
                min_lat=37.7,
                max_lon=-122.5,
                max_lat=37.8,
                data_source="naip",
            )

        prep = validate_prepare_training_data_input(
            images_dir="imgs", labels_dir="lbls", tile_size=256
        )
        assert prep.tile_size == 256


class TestMCPProgressJobsResourcesAndNewTools:
    """End-to-end tests for new MCP tools, resources, and progress notifications."""

    def test_progress_notifications_with_mock_context(
        self, sample_geotiff, temp_output_dir
    ):
        from geoai_mcp_server.server import auto_segment_image

        ctx = MagicMock()
        ctx.report_progress = AsyncMock()

        class _FakeSam:
            def __init__(self, **kwargs):
                self.masks = [{"area": 120}]

            def generate(self, source, output, **kwargs):
                Path(output).write_bytes(b"mask")

        mock_sam = SimpleNamespace(SamGeo=_FakeSam)
        cfg = GeoAIConfig(
            input_dir=sample_geotiff.parent,
            output_dir=temp_output_dir,
            device="cpu",
        )
        with (
            patch("geoai_mcp_server.server.config", cfg),
            patch(
                "geoai_mcp_server.server._get_geoai_module",
                return_value=mock_sam,
            ),
        ):
            res = asyncio.run(
                auto_segment_image(
                    image_path=sample_geotiff.name,
                    output_format="geotiff",
                    clean_results=False,
                    ctx=ctx,
                )
            )
        assert res["success"] is True
        assert ctx.report_progress.await_count >= 2

        # Also verify SDK 1.6.0-style reporter accepting only (progress, total) without message
        calls_no_msg: list[tuple] = []

        class _LegacyCtx:
            async def report_progress(self, progress: float, total: float = 100.0):
                calls_no_msg.append((progress, total))

        from geoai_mcp_server.server import _report_progress

        asyncio.run(_report_progress(_LegacyCtx(), 50, 100, "halfway"))
        assert calls_no_msg == [(50, 100)]

    def test_config_rejects_zero_gpu_or_cache_limits(
        self, temp_input_dir, temp_output_dir
    ):
        with pytest.raises(ValueError, match="max_concurrent_gpu"):
            GeoAIConfig(
                input_dir=temp_input_dir,
                output_dir=temp_output_dir,
                max_concurrent_gpu=0,
            )
        with pytest.raises(ValueError, match="model_cache_size"):
            GeoAIConfig(
                input_dir=temp_input_dir,
                output_dir=temp_output_dir,
                model_cache_size=0,
            )

    def test_download_overture_data_and_validation(
        self, temp_input_dir, temp_output_dir
    ):
        from geoai_mcp_server.server import download_overture_data

        def _fake_overture(bbox, output, overture_type="building"):
            Path(output).write_text(
                '{"type": "FeatureCollection", "features": []}', encoding="utf-8"
            )
            return output

        mock_dl = SimpleNamespace(download_overture_buildings=_fake_overture)
        cfg = GeoAIConfig(
            input_dir=temp_input_dir,
            output_dir=temp_output_dir,
            device="cpu",
        )
        with (
            patch("geoai_mcp_server.server.config", cfg),
            patch("geoai_mcp_server.server._get_geoai_module", return_value=mock_dl),
        ):
            res = asyncio.run(
                download_overture_data(
                    min_lon=-122.5,
                    min_lat=37.7,
                    max_lon=-122.4,
                    max_lat=37.8,
                    overture_type="building",
                    output_format="geojson",
                    output_filename="sf_buildings.geojson",
                )
            )
            assert res["success"] is True
            assert res["num_files"] == 1
            assert Path(res["output_files"][0]).is_file()

            bad_type = asyncio.run(
                download_overture_data(
                    -122.5, 37.7, -122.4, 37.8, overture_type="invalid_type"
                )
            )
            assert bad_type["success"] is False

            traversal = asyncio.run(
                download_overture_data(
                    -122.5,
                    37.7,
                    -122.4,
                    37.8,
                    output_filename="../../escape.geojson",
                )
            )
            assert traversal["success"] is False

    def test_pipeline_tools_and_async_job_tools(self, temp_input_dir, temp_output_dir):
        from geoai_mcp_server.server import (
            cancel_job,
            get_job_status,
            job_manager,
            list_jobs,
            list_pipeline_steps,
            run_pipeline_config,
            submit_job,
        )

        job_manager.clear()
        cfg = GeoAIConfig(
            input_dir=temp_input_dir,
            output_dir=temp_output_dir,
            device="cpu",
        )
        pipe_cfg = temp_input_dir / "pipe.json"
        pipe_cfg.write_text(
            json.dumps(
                {
                    "name": "mcp_test_pipe",
                    "steps": [
                        {"type": "GlobStep", "extensions": [".tif"]},
                        {"type": "CleanMaskStep", "min_island_size": 10},
                    ],
                }
            ),
            encoding="utf-8",
        )

        async def _run():
            with patch("geoai_mcp_server.server.config", cfg):
                steps_res = await list_pipeline_steps()
                assert steps_res["success"] is True
                assert steps_res["count"] >= 4

                dry_res = await run_pipeline_config(
                    config_path="pipe.json", dry_run=True
                )
                assert dry_res["success"] is True
                assert dry_res["dry_run"] is True
                assert dry_res["pipeline_name"] == "mcp_test_pipe"

                # Create a real valid config OUTSIDE temp_input_dir so traversal rejection is proved
                outside_cfg = temp_input_dir.parent / "outside.json"
                outside_cfg.write_text(
                    pipe_cfg.read_text(encoding="utf-8"), encoding="utf-8"
                )
                try:
                    bad_res = await run_pipeline_config(
                        config_path="../outside.json", dry_run=True
                    )
                    assert bad_res["success"] is False
                    assert (
                        ".." in bad_res["message"]
                        or "outside" in bad_res["message"].lower()
                    )
                finally:
                    outside_cfg.unlink(missing_ok=True)

                # Config with checkpoint_dir escaping output_dir must be rejected
                escape_ckpt_cfg = temp_input_dir / "escape_ckpt.json"
                escape_ckpt_cfg.write_text(
                    json.dumps(
                        {
                            "name": "escape_ckpt",
                            "checkpoint_dir": "../escaped_checkpoints",
                            "steps": [{"type": "GlobStep", "extensions": [".tif"]}],
                        }
                    ),
                    encoding="utf-8",
                )
                bad_ckpt = await run_pipeline_config(
                    config_path="escape_ckpt.json", dry_run=True
                )
                assert bad_ckpt["success"] is False
                assert "access denied" in bad_ckpt["message"].lower()

                # Relative step path pointing through a symlink outside workspace must be rejected
                outside_model = temp_input_dir.parent / "outside_model.pth"
                outside_model.write_bytes(b"fake")
                escape_link = temp_input_dir / "escape_model.pth"
                try:
                    escape_link.symlink_to(outside_model)
                    escape_step_cfg = temp_input_dir / "escape_step.json"
                    escape_step_cfg.write_text(
                        json.dumps(
                            {
                                "name": "escape_step",
                                "steps": [
                                    {
                                        "type": "SemanticSegmentationStep",
                                        "model_path": "escape_model.pth",
                                    }
                                ],
                            }
                        ),
                        encoding="utf-8",
                    )
                    bad_step = await run_pipeline_config(
                        config_path="escape_step.json", dry_run=True
                    )
                    assert bad_step["success"] is False
                    assert "access denied" in bad_step["message"].lower()
                finally:
                    escape_link.unlink(missing_ok=True)
                    outside_model.unlink(missing_ok=True)

                # Relative step path inside input_dir resolves canonically under input_dir
                local_model = temp_input_dir / "local_model.pth"
                local_model.write_bytes(b"fake")
                valid_rel_cfg = temp_input_dir / "valid_rel_step.json"
                valid_rel_cfg.write_text(
                    json.dumps(
                        {
                            "name": "valid_rel_step",
                            "steps": [
                                {
                                    "type": "SemanticSegmentationStep",
                                    "model_path": "local_model.pth",
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                good_rel = await run_pipeline_config(
                    config_path="valid_rel_step.json", dry_run=True
                )
                assert good_rel["success"] is True
                assert good_rel["pipeline_name"] == "valid_rel_step"

                # Ensemble checkpoint list in model_path must remain a list of resolved paths
                local_model_2 = temp_input_dir / "local_model_2.pth"
                local_model_2.write_bytes(b"fake2")
                ensemble_cfg = temp_input_dir / "ensemble_step.json"
                ensemble_cfg.write_text(
                    json.dumps(
                        {
                            "name": "ensemble_step",
                            "steps": [
                                {
                                    "type": "SemanticSegmentationStep",
                                    "model_path": [
                                        "local_model.pth",
                                        str(local_model_2),
                                    ],
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                captured_pipes: list = []
                import geoai.pipeline as real_pipeline_mod

                orig_pipeline_cls = real_pipeline_mod.Pipeline

                def _capture_pipeline(*args, **kwargs):
                    p = orig_pipeline_cls(*args, **kwargs)
                    captured_pipes.append(p)
                    return p

                with patch.object(real_pipeline_mod, "Pipeline", _capture_pipeline):
                    ens_res = await run_pipeline_config(
                        config_path="ensemble_step.json", dry_run=True
                    )
                assert ens_res["success"] is True
                assert len(captured_pipes) == 1
                seg_step = captured_pipes[0].steps[0]
                assert isinstance(seg_step.model_path, list)
                assert seg_step.model_path == [
                    str(local_model.resolve()),
                    str(local_model_2.resolve()),
                ]

                # Ensemble list with an escaping path must be rejected
                bad_ens_cfg = temp_input_dir / "bad_ensemble.json"
                bad_ens_cfg.write_text(
                    json.dumps(
                        {
                            "name": "bad_ensemble",
                            "steps": [
                                {
                                    "type": "SemanticSegmentationStep",
                                    "model_path": [
                                        "local_model.pth",
                                        "../escape.pth",
                                    ],
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                bad_ens = await run_pipeline_config(
                    config_path="bad_ensemble.json", dry_run=True
                )
                assert bad_ens["success"] is False
                assert "access denied" in bad_ens["message"].lower()

                # Non-dict step entries must fail with a clear validation error
                bad_step_type_cfg = temp_input_dir / "bad_step_type.json"
                bad_step_type_cfg.write_text(
                    json.dumps({"name": "bad_step_type", "steps": ["not_a_dict"]}),
                    encoding="utf-8",
                )
                bad_step_type = await run_pipeline_config(
                    config_path="bad_step_type.json", dry_run=True
                )
                assert bad_step_type["success"] is False
                assert "mapping" in bad_step_type["message"].lower()

                # Absolute output_filename in MosaicStep must be rejected
                bad_mosaic_cfg = temp_input_dir / "bad_mosaic.json"
                bad_mosaic_cfg.write_text(
                    json.dumps(
                        {
                            "name": "bad_mosaic",
                            "steps": [
                                {
                                    "type": "MosaicStep",
                                    "output_filename": "/tmp/escaped_mosaic.tif",
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                bad_mosaic = await run_pipeline_config(
                    config_path="bad_mosaic.json", dry_run=True
                )
                assert bad_mosaic["success"] is False
                assert "access denied" in bad_mosaic["message"].lower()

                # Remote HuggingFace model IDs and remote checkpoint filenames absent locally are preserved
                remote_cfg = temp_input_dir / "remote_model_step.json"
                remote_cfg.write_text(
                    json.dumps(
                        {
                            "name": "remote_model_step",
                            "steps": [
                                {
                                    "type": "SemanticSegmentationStep",
                                    "model_path": "opengeos/building-segmentation",
                                },
                                {
                                    "type": "CanopyHeightStep",
                                    "checkpoint_path": "checkpoint.pth",
                                },
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                captured_remote: list = []

                def _capture_remote_pipeline(*args, **kwargs):
                    p = orig_pipeline_cls(*args, **kwargs)
                    captured_remote.append(p)
                    return p

                with patch.object(
                    real_pipeline_mod, "Pipeline", _capture_remote_pipeline
                ):
                    rem_res = await run_pipeline_config(
                        config_path="remote_model_step.json", dry_run=True
                    )
                assert rem_res["success"] is True
                assert len(captured_remote) == 1
                assert (
                    captured_remote[0].steps[0].model_path
                    == "opengeos/building-segmentation"
                )
                assert captured_remote[0].steps[1].checkpoint_path == "checkpoint.pth"

                # STACDownloadStep escaping string aoi file path must be rejected
                bad_aoi_cfg = temp_input_dir / "bad_aoi.json"
                bad_aoi_cfg.write_text(
                    json.dumps(
                        {
                            "name": "bad_aoi",
                            "steps": [
                                {
                                    "type": "STACDownloadStep",
                                    "collection": "sentinel-2-l2a",
                                    "aoi": "/etc/hosts",
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                bad_aoi = await run_pipeline_config(
                    config_path="bad_aoi.json", dry_run=True
                )
                assert bad_aoi["success"] is False
                assert "access denied" in bad_aoi["message"].lower()

                # Path separators or traversal in suffix must be rejected
                bad_suffix_cfg = temp_input_dir / "bad_suffix.json"
                bad_suffix_cfg.write_text(
                    json.dumps(
                        {
                            "name": "bad_suffix",
                            "steps": [
                                {
                                    "type": "CleanMaskStep",
                                    "suffix": "/../../escaped",
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                bad_suffix = await run_pipeline_config(
                    config_path="bad_suffix.json", dry_run=True
                )
                assert bad_suffix["success"] is False
                assert "access denied" in bad_suffix["message"].lower()

                # output_filename symlink escape inside output_subdir must be rejected
                subdir = temp_output_dir / "jobs"
                subdir.mkdir(exist_ok=True)
                outside_dir = temp_output_dir.parent / "outside_dir"
                outside_dir.mkdir(exist_ok=True)
                escape_subdir_link = subdir / "link"
                try:
                    escape_subdir_link.symlink_to(outside_dir)
                    subdir_mosaic_cfg = temp_input_dir / "subdir_mosaic.json"
                    subdir_mosaic_cfg.write_text(
                        json.dumps(
                            {
                                "name": "subdir_mosaic",
                                "steps": [
                                    {
                                        "type": "MosaicStep",
                                        "output_filename": "link/mosaic.tif",
                                    }
                                ],
                            }
                        ),
                        encoding="utf-8",
                    )
                    bad_sub_mosaic = await run_pipeline_config(
                        config_path="subdir_mosaic.json",
                        output_subdir="jobs",
                        dry_run=True,
                    )
                    assert bad_sub_mosaic["success"] is False
                    assert "access denied" in bad_sub_mosaic["message"].lower()
                finally:
                    escape_subdir_link.unlink(missing_ok=True)
                    outside_dir.rmdir()

                # Submit pipeline dry-run as async background job
                sub = await submit_job(
                    tool_name="run_pipeline_config",
                    params={"config_path": "pipe.json", "dry_run": True},
                )
                assert sub["success"] is True
                jid = sub["job_id"]

                for _ in range(50):
                    st = await get_job_status(jid)
                    if st["status"] == JOB_COMPLETED:
                        break
                    await asyncio.sleep(0.01)

                final_st = await get_job_status(jid)
                assert final_st["success"] is True
                assert final_st["status"] == JOB_COMPLETED
                assert final_st["job"]["result"]["pipeline_name"] == "mcp_test_pipe"

                listed = await list_jobs()
                assert listed["success"] is True
                assert listed["total_count"] >= 1

                # Invalid tool name rejected
                bad_tool = await submit_job(tool_name="submit_job")
                assert bad_tool["success"] is False

                # Unknown job cancel
                bad_cancel = await cancel_job("job_does_not_exist")
                assert bad_cancel["success"] is False

        asyncio.run(_run())

    def test_workspace_resources_return_valid_json(
        self, sample_geotiff, temp_output_dir
    ):
        from geoai_mcp_server.server import (
            mcp,
            workspace_config_resource,
            workspace_files_resource,
            workspace_jobs_resource,
            workspace_models_resource,
        )

        (temp_output_dir / "result.geojson").write_text("{}", encoding="utf-8")
        cfg = GeoAIConfig(
            input_dir=sample_geotiff.parent,
            output_dir=temp_output_dir,
            device="cpu",
            model_cache_size=4,
            max_concurrent_gpu=2,
        )

        with patch("geoai_mcp_server.server.config", cfg):
            files_data = json.loads(workspace_files_resource())
            assert any(
                f["name"] == sample_geotiff.name for f in files_data["input_files"]
            )
            assert any(
                f["name"] == "result.geojson" for f in files_data["output_files"]
            )

            config_data = json.loads(workspace_config_resource())
            assert config_data["device"] == "cpu"
            assert config_data["model_cache_size"] == 4
            assert config_data["max_concurrent_gpu"] == 2

            jobs_data = json.loads(workspace_jobs_resource())
            assert "jobs" in jobs_data

            models_data = json.loads(workspace_models_resource())
            assert "cache" in models_data
            assert "gpu_concurrency" in models_data
            assert models_data["device"]["configured_device"] == "cpu"

        resources = asyncio.run(mcp.list_resources())
        uris = {str(r.uri) for r in resources}
        assert "geoai://workspace/files" in uris
        assert "geoai://workspace/config" in uris
        assert "geoai://workspace/jobs" in uris
        assert "geoai://workspace/models" in uris
