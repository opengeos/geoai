"""Tests for geoai-mcp-server runtime primitives, async jobs, resources, Overture, and pipeline tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from geoai_mcp_server.config import GeoAIConfig
from geoai_mcp_server.runtime import (
    AsyncJobManager,
    GPUConcurrencyGate,
    JOB_CANCELLED,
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
            assert cancel_res["status"] == JOB_CANCELLED
            assert mgr.get_job_status(slow_job["job_id"])["status"] == JOB_CANCELLED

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

                # Reject path traversal on config_path
                bad_res = await run_pipeline_config(
                    config_path="../outside.json", dry_run=True
                )
                assert bad_res["success"] is False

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
