"""Unit tests for Issue #1039 Batch 9: CLI parity, PipelineTools, and GeoAIWorkflowAgent."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from geoai.cli import collect_doctor_report, main


def _build_agent_stubs() -> dict[str, types.ModuleType]:
    """Build deterministic offline stubs for strands, boto3, botocore, and UI libs."""

    def _passthrough_tool(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def _decorator(fn):
            return fn

        return _decorator

    strands_mod = types.ModuleType("strands")
    strands_mod.tool = _passthrough_tool

    class _FakeAgent:
        def __init__(self, **kwargs):
            self.name = kwargs.get("name")
            self.model = kwargs.get("model")
            self.registered_tools = list(kwargs.get("tools", []))
            self.system_prompt = kwargs.get("system_prompt")
            self.callback_handler = kwargs.get("callback_handler")
            self.agent_kwargs = kwargs

        def __call__(self, prompt):
            return types.SimpleNamespace(final_text=f"echo:{prompt}")

    strands_mod.Agent = _FakeAgent

    class _BaseFakeModel:
        def __init__(self, model_id="default", client_args=None, **kwargs):
            self.config = {"model_id": model_id}
            self.client_args = client_args if client_args is not None else {}
            self.extra_kwargs = kwargs

    class _FakeOllamaModel(_BaseFakeModel):
        def __init__(
            self,
            host="http://localhost:11434",
            model_id="llama3.1",
            client_args=None,
            **kwargs,
        ):
            super().__init__(model_id=model_id, client_args=client_args, **kwargs)
            self.host = host

    class _FakeOpenAIModel(_BaseFakeModel):
        pass

    class _FakeAnthropicModel(_BaseFakeModel):
        pass

    class _FakeGeminiModel(_BaseFakeModel):
        pass

    class _FakeBedrockModel(_BaseFakeModel):
        pass

    models_mod = types.ModuleType("strands.models")
    models_mod.BedrockModel = _FakeBedrockModel
    anthropic_mod = types.ModuleType("strands.models.anthropic")
    anthropic_mod.AnthropicModel = _FakeAnthropicModel
    ollama_mod = types.ModuleType("strands.models.ollama")
    ollama_mod.OllamaModel = _FakeOllamaModel
    openai_mod = types.ModuleType("strands.models.openai")
    openai_mod.OpenAIModel = _FakeOpenAIModel
    gemini_mod = types.ModuleType("strands.models.gemini")
    gemini_mod.GeminiModel = _FakeGeminiModel

    boto3_mod = types.ModuleType("boto3")
    boto3_mod.Session = MagicMock
    botocore_mod = types.ModuleType("botocore")
    botocore_cfg = types.ModuleType("botocore.config")
    botocore_cfg.Config = MagicMock

    leafmap_pkg = types.ModuleType("leafmap")
    leafmap_ml = types.ModuleType("leafmap.maplibregl")

    class _FakeMap:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get_layer_names(self):
            return []

    leafmap_ml.Map = _FakeMap
    leafmap_pkg.maplibregl = leafmap_ml

    ipywidgets_mod = types.ModuleType("ipywidgets")
    ipyevents_mod = types.ModuleType("ipyevents")
    ipyevents_mod.Event = MagicMock
    ipython_mod = types.ModuleType("IPython")
    ipython_disp = types.ModuleType("IPython.display")
    ipython_disp.display = MagicMock()

    return {
        "strands": strands_mod,
        "strands.models": models_mod,
        "strands.models.anthropic": anthropic_mod,
        "strands.models.ollama": ollama_mod,
        "strands.models.openai": openai_mod,
        "strands.models.gemini": gemini_mod,
        "boto3": boto3_mod,
        "botocore": botocore_mod,
        "botocore.config": botocore_cfg,
        "leafmap": leafmap_pkg,
        "leafmap.maplibregl": leafmap_ml,
        "ipywidgets": ipywidgets_mod,
        "ipyevents": ipyevents_mod,
        "IPython": ipython_mod,
        "IPython.display": ipython_disp,
    }


class TestCLILazyAndDiagnostics(unittest.TestCase):
    """Tests for CLI lazy import hygiene, doctor, models, embeddings, and pipeline commands."""

    def setUp(self):
        self.runner = CliRunner()

    def test_cli_import_does_not_load_heavy_ml_libs(self):
        repo_root = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys\n"
            f"sys.path.insert(0, {repo_root!r})\n"
            "import geoai.cli\n"
            "loaded = [m for m in ('torch', 'timm', 'transformers', 'geopandas', 'rasterio') if m in sys.modules]\n"
            "assert not loaded, f'Heavy modules loaded on geoai.cli import: {loaded}'\n"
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
            msg=f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )

    def test_doctor_json_and_text(self):
        with patch.dict(
            os.environ,
            {
                "GEOAI_DEVICE": "cpu",
                "GEOAI_INPUT_DIR": "/tmp/in",
                "GEOAI_OUTPUT_DIR": "/tmp/out",
            },
        ):
            res_json = self.runner.invoke(main, ["doctor", "--json"])
            self.assertEqual(res_json.exit_code, 0, res_json.output)
            data = json.loads(res_json.output)
            self.assertIn("python", data)
            self.assertIn("geoai", data)
            self.assertIn("compute", data)
            self.assertIn("dependencies", data)
            self.assertIn("disk", data)
            self.assertEqual(data["environment"]["GEOAI_DEVICE"], "cpu")
            self.assertEqual(data["environment"]["GEOAI_INPUT_DIR"], "/tmp/in")
            self.assertEqual(data["environment"]["GEOAI_OUTPUT_DIR"], "/tmp/out")
            for dep in (
                "torch",
                "gdal",
                "rasterio",
                "geopandas",
                "onnxruntime",
                "timm",
                "transformers",
                "mcp",
                "strands",
            ):
                self.assertIn(dep, data["dependencies"])

            res_txt = self.runner.invoke(main, ["doctor"])
            self.assertEqual(res_txt.exit_code, 0, res_txt.output)
            self.assertIn("Python:", res_txt.output)
            self.assertIn("Dependencies:", res_txt.output)

    def test_models_list_and_info(self):
        res = self.runner.invoke(
            main, ["models", "list", "--category", "vision", "--json"]
        )
        self.assertEqual(res.exit_code, 0, res.output)
        payload = json.loads(res.output)
        self.assertGreater(payload["count"], 0)
        self.assertIn("prithvi-eo-2.0-300m", payload["models"])

        res_info = self.runner.invoke(
            main, ["models", "info", "prithvi-eo-2.0-300m", "--json"]
        )
        self.assertEqual(res_info.exit_code, 0, res_info.output)
        info = json.loads(res_info.output)
        self.assertEqual(info["id"], "prithvi-eo-2.0-300m")
        self.assertEqual(info["category"], "vision")

        res_bad = self.runner.invoke(main, ["models", "info", "does-not-exist"])
        self.assertNotEqual(res_bad.exit_code, 0)

    def test_embeddings_list_and_info(self):
        res = self.runner.invoke(main, ["embeddings", "list", "--json"])
        self.assertEqual(res.exit_code, 0, res.output)
        payload = json.loads(res.output)
        self.assertGreater(payload["count"], 0)
        self.assertIn("clay", payload["datasets"])
        self.assertIn("google_satellite", payload["datasets"])

        res_kind = self.runner.invoke(
            main, ["embeddings", "list", "--kind", "patch", "--json"]
        )
        self.assertEqual(res_kind.exit_code, 0, res_kind.output)
        patch_payload = json.loads(res_kind.output)
        self.assertTrue(
            all(v["kind"] == "patch" for v in patch_payload["datasets"].values())
        )

    def test_pipeline_list_steps_validate_and_dry_run(self):
        res_steps = self.runner.invoke(main, ["pipeline", "list-steps", "--json"])
        self.assertEqual(res_steps.exit_code, 0, res_steps.output)
        steps_data = json.loads(res_steps.output)
        step_types = {s["type"] for s in steps_data["steps"]}
        self.assertIn("GlobStep", step_types)
        self.assertIn("RasterToVectorStep", step_types)

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "pipe.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "name": "test_pipe",
                        "max_workers": 2,
                        "steps": [
                            {"type": "GlobStep", "extensions": [".tif"]},
                            {"type": "CleanMaskStep", "min_island_size": 10},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (Path(td) / "tile1.tif").write_bytes(b"fake")

            res_val = self.runner.invoke(
                main, ["pipeline", "validate", str(cfg_path), "--json"]
            )
            self.assertEqual(res_val.exit_code, 0, res_val.output)
            val_data = json.loads(res_val.output)
            self.assertTrue(val_data["valid"])
            self.assertEqual(len(val_data["steps"]), 2)

            res_dry = self.runner.invoke(
                main,
                [
                    "pipeline",
                    "run",
                    str(cfg_path),
                    "--input-dir",
                    td,
                    "--dry-run",
                    "--json",
                ],
            )
            self.assertEqual(res_dry.exit_code, 0, res_dry.output)
            dry_data = json.loads(res_dry.output)
            self.assertTrue(dry_data["dry_run"])
            self.assertEqual(dry_data["matched_items"], 1)

            bad_cfg = Path(td) / "bad.json"
            bad_cfg.write_text(
                json.dumps({"name": "bad", "steps": [{"type": "NonExistentStep"}]}),
                encoding="utf-8",
            )
            res_bad = self.runner.invoke(
                main, ["pipeline", "validate", str(bad_cfg), "--json"]
            )
            self.assertNotEqual(res_bad.exit_code, 0)
            bad_data = json.loads(res_bad.output)
            self.assertFalse(bad_data["valid"])
            self.assertTrue(bad_data["errors"])


class TestCLIStatelessCommandGroups(unittest.TestCase):
    """Tests for segment, detect, classify, change, raster, and vector CLI commands."""

    def setUp(self):
        self.runner = CliRunner()

    def test_segment_subcommands_delegate_lazily(self):
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "img.tif"
            model_file = Path(td) / "model.pth"
            img.write_bytes(b"tif")
            model_file.write_bytes(b"pth")
            out = str(Path(td) / "out.tif")

            fake_auto_model = MagicMock()
            fake_auto_cls = MagicMock()
            fake_auto_cls.from_pretrained.return_value = fake_auto_model
            fake_auto_mod = types.SimpleNamespace(AutoGeoModel=fake_auto_cls)

            fake_train_mod = types.SimpleNamespace(
                semantic_segmentation=MagicMock(),
                object_detection=MagicMock(),
            )
            fake_sam_inst = MagicMock()
            fake_sam_cls = MagicMock(return_value=fake_sam_inst)
            fake_sam_mod = types.SimpleNamespace(SamGeo=fake_sam_cls)
            fake_utils_mod = types.SimpleNamespace(
                clean_instance_mask=MagicMock(return_value=out),
            )

            with patch.dict(
                sys.modules,
                {
                    "geoai.auto": fake_auto_mod,
                    "geoai.train": fake_train_mod,
                    "geoai.sam": fake_sam_mod,
                },
            ):
                r_auto = self.runner.invoke(
                    main,
                    [
                        "segment",
                        "auto",
                        str(img),
                        "-m",
                        "org/model",
                        "-o",
                        out,
                        "--json",
                    ],
                )
                self.assertEqual(r_auto.exit_code, 0, r_auto.output)
                fake_auto_cls.from_pretrained.assert_called_once()
                fake_auto_model.predict.assert_called_once()

                r_sem = self.runner.invoke(
                    main,
                    [
                        "segment",
                        "semantic",
                        str(img),
                        "-m",
                        str(model_file),
                        "-o",
                        out,
                        "--json",
                    ],
                )
                self.assertEqual(r_sem.exit_code, 0, r_sem.output)
                fake_train_mod.semantic_segmentation.assert_called_once()

                r_sam = self.runner.invoke(
                    main, ["segment", "sam", str(img), "-o", out, "--json"]
                )
                self.assertEqual(r_sam.exit_code, 0, r_sam.output)
                fake_sam_cls.assert_called_once()
                fake_sam_inst.generate.assert_called_once()

            with patch(
                "geoai.utils.clean_instance_mask", fake_utils_mod.clean_instance_mask
            ):
                r_clean = self.runner.invoke(
                    main,
                    [
                        "segment",
                        "clean",
                        str(img),
                        "-o",
                        out,
                        "--min-area",
                        "25",
                        "--json",
                    ],
                )
                self.assertEqual(r_clean.exit_code, 0, r_clean.output)
                fake_utils_mod.clean_instance_mask.assert_called_once()

    def test_detect_classify_change_subcommands(self):
        with tempfile.TemporaryDirectory() as td:
            img1 = Path(td) / "t1.tif"
            img2 = Path(td) / "t2.tif"
            model_file = Path(td) / "model.pth"
            img1.write_bytes(b"1")
            img2.write_bytes(b"2")
            model_file.write_bytes(b"m")
            out = str(Path(td) / "out.geojson")

            fake_train = types.SimpleNamespace(object_detection=MagicMock())
            fake_rfdetr = types.SimpleNamespace(rfdetr_detect=MagicMock())
            fake_moondream = types.SimpleNamespace(
                moondream_detect=MagicMock(return_value={"objects": [{"x_min": 0.1}]})
            )
            fake_classify = types.SimpleNamespace(classify_image=MagicMock())
            fake_change = types.SimpleNamespace(changestar_detect=MagicMock())

            with patch.dict(
                sys.modules,
                {
                    "geoai.train": fake_train,
                    "geoai.rfdetr": fake_rfdetr,
                    "geoai.moondream": fake_moondream,
                    "geoai.classify": fake_classify,
                    "geoai.change_detection": fake_change,
                },
            ):
                r_obj = self.runner.invoke(
                    main,
                    [
                        "detect",
                        "objects",
                        str(img1),
                        "-m",
                        str(model_file),
                        "-o",
                        out,
                        "--json",
                    ],
                )
                self.assertEqual(r_obj.exit_code, 0, r_obj.output)
                fake_train.object_detection.assert_called_once()

                r_rf = self.runner.invoke(
                    main, ["detect", "rfdetr", str(img1), "-o", out, "--json"]
                )
                self.assertEqual(r_rf.exit_code, 0, r_rf.output)
                fake_rfdetr.rfdetr_detect.assert_called_once()

                r_md = self.runner.invoke(
                    main,
                    [
                        "detect",
                        "moondream",
                        str(img1),
                        "--prompt",
                        "building",
                        "-o",
                        out,
                        "--json",
                    ],
                )
                self.assertEqual(r_md.exit_code, 0, r_md.output)
                self.assertEqual(json.loads(r_md.output)["count"], 1)

                r_cls = self.runner.invoke(
                    main,
                    [
                        "classify",
                        "predict",
                        str(img1),
                        "-m",
                        str(model_file),
                        "-o",
                        out,
                        "--json",
                    ],
                )
                self.assertEqual(r_cls.exit_code, 0, r_cls.output)
                fake_classify.classify_image.assert_called_once()

                r_chg = self.runner.invoke(
                    main,
                    ["change", "detect", str(img1), str(img2), "-o", out, "--json"],
                )
                self.assertEqual(r_chg.exit_code, 0, r_chg.output)
                fake_change.changestar_detect.assert_called_once()

    def test_raster_and_vector_subcommands(self):
        with tempfile.TemporaryDirectory() as td:
            raster_file = Path(td) / "r.tif"
            vec_file = Path(td) / "v.geojson"
            raster_file.write_bytes(b"tif")
            vec_file.write_text('{"type": "FeatureCollection", "features": []}')
            out_tif = str(Path(td) / "out.tif")
            out_vec = str(Path(td) / "out.geojson")

            fake_gdf = MagicMock()
            fake_gdf.__len__.return_value = 2
            fake_gdf.columns = ["area", "geometry"]

            with (
                patch(
                    "geoai.utils.get_raster_info",
                    return_value={"width": 64, "height": 64},
                ),
                patch("geoai.utils.clip_raster_by_bbox") as mock_clip,
                patch("geoai.utils.mosaic_geotiffs") as mock_mosaic,
                patch(
                    "geoai.utils.raster_to_vector", return_value=fake_gdf
                ) as mock_r2v,
                patch("geoai.utils.get_vector_info", return_value={"feature_count": 2}),
                patch("geoai.utils.regularize", return_value=fake_gdf) as mock_reg,
                patch(
                    "geoai.utils.smooth_vector", return_value=fake_gdf
                ) as mock_smooth,
                patch(
                    "geoai.utils.add_geometric_properties", return_value=fake_gdf
                ) as mock_props,
            ):
                r1 = self.runner.invoke(
                    main, ["raster", "info", str(raster_file), "--json"]
                )
                self.assertEqual(r1.exit_code, 0, r1.output)
                self.assertEqual(json.loads(r1.output)["width"], 64)

                r2 = self.runner.invoke(
                    main,
                    [
                        "raster",
                        "clip",
                        str(raster_file),
                        "-o",
                        out_tif,
                        "--bbox",
                        "-122.5,37.7,-122.4,37.8",
                        "--json",
                    ],
                )
                self.assertEqual(r2.exit_code, 0, r2.output)
                mock_clip.assert_called_once()

                r3 = self.runner.invoke(
                    main, ["raster", "mosaic", td, "-o", out_tif, "--json"]
                )
                self.assertEqual(r3.exit_code, 0, r3.output)
                mock_mosaic.assert_called_once()

                # mosaic_geotiffs returning False must fail the CLI command
                mock_mosaic.return_value = False
                r3_fail = self.runner.invoke(
                    main, ["raster", "mosaic", td, "-o", out_tif]
                )
                self.assertNotEqual(r3_fail.exit_code, 0)
                mock_mosaic.return_value = None

                r4 = self.runner.invoke(
                    main,
                    ["raster", "to-vector", str(raster_file), "-o", out_vec, "--json"],
                )
                self.assertEqual(r4.exit_code, 0, r4.output)
                mock_r2v.assert_called_once()

                v1 = self.runner.invoke(
                    main, ["vector", "info", str(vec_file), "--json"]
                )
                self.assertEqual(v1.exit_code, 0, v1.output)
                self.assertEqual(json.loads(v1.output)["feature_count"], 2)

                v2 = self.runner.invoke(
                    main,
                    ["vector", "regularize", str(vec_file), "-o", out_vec, "--json"],
                )
                self.assertEqual(v2.exit_code, 0, v2.output)
                mock_reg.assert_called_once()

                v3 = self.runner.invoke(
                    main, ["vector", "smooth", str(vec_file), "-o", out_vec, "--json"]
                )
                self.assertEqual(v3.exit_code, 0, v3.output)
                mock_smooth.assert_called_once()

                v4 = self.runner.invoke(
                    main,
                    ["vector", "properties", str(vec_file), "-o", out_vec, "--json"],
                )
                self.assertEqual(v4.exit_code, 0, v4.output)
                mock_props.assert_called_once()
                fake_gdf.to_file.assert_called_once_with(out_vec)


class TestPipelineToolsSandboxing(unittest.TestCase):
    """Tests for sandboxed PipelineTools validation, building, and dry-run execution."""

    def test_list_build_validate_and_dry_run_within_workspace(self):
        from geoai.agents.pipeline_tools import PipelineTools

        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "inputs"
            in_dir.mkdir()
            (in_dir / "scene.tif").write_bytes(b"tif")

            tools = PipelineTools(workspace_dir=td)
            steps_payload = json.loads(tools.list_available_steps())
            step_names = {s["type"] for s in steps_payload["steps"]}
            self.assertIn("GlobStep", step_names)
            self.assertIn("CleanMaskStep", step_names)

            built = json.loads(
                tools.build_pipeline_config(
                    steps=[
                        {"type": "GlobStep", "extensions": [".tif"]},
                        {"type": "CleanMaskStep", "min_island_size": 50},
                    ],
                    name="demo_pipe",
                    max_workers=2,
                    output_path="configs/demo.json",
                )
            )
            self.assertTrue(built["valid"])
            self.assertTrue(os.path.isfile(built["saved_path"]))

            validated = json.loads(tools.validate_pipeline("configs/demo.json"))
            self.assertTrue(validated["valid"])
            self.assertEqual(validated["name"], "demo_pipe")

            dry_run = json.loads(
                tools.run_pipeline(
                    "configs/demo.json",
                    input_dir="inputs",
                    output_dir="outputs",
                    dry_run=True,
                )
            )
            self.assertTrue(dry_run["success"])
            self.assertTrue(dry_run["dry_run"])
            self.assertEqual(dry_run["matched_count"], 1)

    def test_rejects_traversal_and_outside_workspace_paths(self):
        from geoai.agents.pipeline_tools import PipelineTools

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            outside_cfg = Path(outside) / "escape.json"
            outside_cfg.write_text('{"name": "x", "steps": [{"type": "GlobStep"}]}')
            tools = PipelineTools(workspace_dir=ws)

            with self.assertRaises(ValueError):
                tools.validate_pipeline("../escape.json")

            with self.assertRaises(ValueError):
                tools.validate_pipeline(str(outside_cfg))

            with self.assertRaises(ValueError):
                tools.build_pipeline_config(
                    steps=[{"type": "GlobStep"}],
                    name="escape",
                    output_path="../escape.json",
                )

            inline_ok = json.dumps(
                {"name": "ok", "steps": [{"type": "GlobStep", "extensions": [".tif"]}]}
            )
            with self.assertRaises(ValueError):
                tools.run_pipeline(inline_ok, input_dir=outside, dry_run=True)

            with self.assertRaises(ValueError):
                tools.run_pipeline(inline_ok, output_dir="../outside_out", dry_run=True)

            # Out-of-workspace step parameter flagged by validate_pipeline and blocked by run_pipeline
            inline_bad_step = json.dumps(
                {
                    "name": "bad_step_path",
                    "steps": [
                        {
                            "type": "ONNXInferenceStep",
                            "model_path": str(Path(outside) / "model.onnx"),
                        }
                    ],
                }
            )
            val = json.loads(tools.validate_pipeline(inline_bad_step))
            self.assertFalse(val["valid"])
            self.assertTrue(any("Access denied" in e for e in val["errors"]))

            with self.assertRaises(ValueError):
                tools.run_pipeline(inline_bad_step, dry_run=True)

            # Symlink escape inside workspace must also be rejected
            symlink_path = Path(ws) / "link_outside"
            os.symlink(outside, symlink_path)
            with self.assertRaises(ValueError):
                tools.run_pipeline(inline_ok, input_dir="link_outside", dry_run=True)

            # Unsupported executor_type must fail validation
            bad_exec = json.dumps(
                {
                    "name": "bad_exec",
                    "executor_type": "process",
                    "steps": [{"type": "GlobStep"}],
                }
            )
            exec_val = json.loads(tools.validate_pipeline(bad_exec))
            self.assertFalse(exec_val["valid"])
            self.assertTrue(any("executor_type" in e for e in exec_val["errors"]))

            # Unsupported config extension must be rejected by build_pipeline_config
            with self.assertRaises(ValueError):
                tools.build_pipeline_config(
                    steps=[{"type": "GlobStep"}],
                    name="bad_ext",
                    output_path="configs/demo.txt",
                )

            # Symlinked input file inside input_dir pointing outside workspace must be rejected
            in_dir = Path(ws) / "inputs_sym"
            in_dir.mkdir()
            outside_tif = Path(outside) / "secret.tif"
            outside_tif.write_bytes(b"tif")
            os.symlink(outside_tif, in_dir / "linked.tif")
            with self.assertRaises(ValueError):
                tools.run_pipeline(inline_ok, input_dir="inputs_sym", dry_run=True)

    def test_validate_build_and_dry_run_enforce_pipeline_validate(self):
        from geoai.agents.pipeline_tools import PipelineTools

        with tempfile.TemporaryDirectory() as td:
            tools = PipelineTools(workspace_dir=td)
            bad = [
                {"type": "CleanMaskStep", "name": "dup", "connectivity": 6},
                {"type": "TemporalCompositeStep", "name": "dup", "method": "avg"},
            ]
            bad_cfg = json.dumps({"name": "bad_pipe", "steps": bad})
            val = json.loads(tools.validate_pipeline(bad_cfg))
            self.assertFalse(val["valid"])
            for msg in ("connectivity", "Duplicate step name", "method"):
                self.assertIn(msg, " ".join(val["errors"]))
            built = json.loads(
                tools.build_pipeline_config(bad, "bad_pipe", output_path="c/bad.json")
            )
            self.assertFalse(built["valid"])
            self.assertFalse((Path(td) / "c/bad.json").exists())
            for dry_run in (True, False):
                res = json.loads(tools.run_pipeline(bad_cfg, dry_run=dry_run))
                self.assertFalse(res["success"])
                self.assertTrue(res["errors"])
            for cfg in (
                {
                    "name": "t",
                    "steps": [{"type": "CleanMaskStep", "min_island_size": "x"}],
                },
                {"name": "u", "unknown_option": 1, "steps": [{"type": "GlobStep"}]},
            ):
                m_val = json.loads(tools.validate_pipeline(json.dumps(cfg)))
                self.assertFalse(m_val["valid"])
                self.assertTrue(
                    any("Pipeline validation failed:" in e for e in m_val["errors"])
                )
            inputs_dir = Path(td) / "inputs"
            inputs_dir.mkdir()
            (inputs_dir / "sample.tif").write_bytes(b"tif")
            g = [{"type": "GlobStep"}]
            g_cfg = json.dumps({"name": "w", "steps": g})
            for raw, key in (
                (tools.validate_pipeline(g_cfg), "valid"),
                (tools.build_pipeline_config(steps=g), "valid"),
                (tools.run_pipeline(g_cfg, dry_run=True), "success"),
                (
                    tools.run_pipeline(g_cfg, input_dir="inputs", dry_run=False),
                    "success",
                ),
            ):
                res = json.loads(raw)
                self.assertTrue(res[key])
                self.assertTrue(any("GlobStep" in w for w in res["warnings"]))

    def test_rejects_uncovered_step_path_parameters(self):
        from geoai.agents.pipeline_tools import PipelineTools

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            tools = PipelineTools(workspace_dir=ws)
            bad_cases = [
                (
                    "CanopyHeightStep",
                    "checkpoint_path",
                    str(Path(outside) / "escape.ckpt"),
                ),
                ("CanopyHeightStep", "checkpoint_path", "../escape.ckpt"),
                ("MosaicStep", "mask_file", str(Path(outside) / "mask.tif")),
                ("MosaicStep", "mask_file", "../mask.tif"),
                (
                    "STACDownloadStep",
                    "aoi",
                    str(Path(outside) / "outside.geojson"),
                ),
                ("STACDownloadStep", "aoi", "../aoi.geojson"),
            ]
            for idx, (step_type, param, bad_val) in enumerate(bad_cases):
                with self.subTest(step_type=step_type, param=param, bad_val=bad_val):
                    steps = [{"type": step_type, param: bad_val}]
                    cfg = json.dumps({"name": f"bad_{idx}", "steps": steps})
                    val = json.loads(tools.validate_pipeline(cfg))
                    self.assertFalse(val["valid"])
                    self.assertTrue(
                        any("Access denied" in e for e in val["errors"]),
                        val["errors"],
                    )
                    out_cfg = f"configs/bad_{idx}.json"
                    built = json.loads(
                        tools.build_pipeline_config(
                            steps=steps, name=f"bad_{idx}", output_path=out_cfg
                        )
                    )
                    self.assertFalse(built["valid"])
                    self.assertFalse((Path(ws) / out_cfg).exists())
                    with self.assertRaises(ValueError):
                        tools.run_pipeline(cfg, dry_run=True)

            valid_steps = [
                {
                    "type": "STACDownloadStep",
                    "name": "stac_rel",
                    "aoi": "aois/study.geojson",
                },
                {
                    "type": "STACDownloadStep",
                    "name": "stac_bbox",
                    "aoi": [-122.5, 37.5, -122.0, 38.0],
                },
                {
                    "type": "STACDownloadStep",
                    "name": "stac_geojson",
                    "aoi": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [-122.5, 37.5],
                                [-122.0, 37.5],
                                [-122.0, 38.0],
                                [-122.5, 38.0],
                                [-122.5, 37.5],
                            ]
                        ],
                    },
                },
                {
                    "type": "CanopyHeightStep",
                    "name": "canopy_none",
                    "checkpoint_path": None,
                },
                {"type": "MosaicStep", "name": "mosaic_none", "mask_file": None},
            ]
            for step in valid_steps:
                with self.subTest(valid_step=step["name"]):
                    cfg = json.dumps({"name": step["name"], "steps": [step]})
                    val = json.loads(tools.validate_pipeline(cfg))
                    self.assertTrue(val["valid"], val["errors"])

    def test_rejects_filename_and_fragment_traversal_in_steps(self):
        from geoai.agents.pipeline_tools import PipelineTools

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            tools = PipelineTools(workspace_dir=ws)
            bad_filenames = [
                "../escape.tif",
                "..\\escape.tif",
                "sub/escape.tif",
                "C:escape.tif",
                str(Path(outside) / "escape.tif"),
                "",
                ".",
                "..",
                None,
                "bad\x00.tif",
            ]
            for step_type in ("TemporalCompositeStep", "MosaicStep"):
                for idx, bad_name in enumerate(bad_filenames):
                    with self.subTest(step_type=step_type, output_filename=bad_name):
                        steps = [{"type": step_type, "output_filename": bad_name}]
                        cfg = json.dumps({"name": f"fn_{idx}", "steps": steps})
                        val = json.loads(tools.validate_pipeline(cfg))
                        self.assertFalse(val["valid"])
                        self.assertTrue(
                            any("Access denied" in e for e in val["errors"]),
                            val["errors"],
                        )
                        out_cfg = f"configs/fn_{step_type}_{idx}.json"
                        built = json.loads(
                            tools.build_pipeline_config(
                                steps=steps,
                                name=f"fn_{idx}",
                                output_path=out_cfg,
                            )
                        )
                        self.assertFalse(built["valid"])
                        self.assertFalse((Path(ws) / out_cfg).exists())
                        with self.assertRaises(ValueError):
                            tools.run_pipeline(cfg, dry_run=True)

            bad_fragments = [
                ("CleanMaskStep", "suffix", "/../../escape"),
                ("CleanMaskStep", "suffix", "\\..\\escape"),
                ("CleanMaskStep", "suffix", "C:escape"),
                ("CleanMaskStep", "suffix", ".."),
                ("CleanMaskStep", "suffix", "_ok\x00"),
                ("CleanMaskStep", "suffix", ["\\..\\x"]),
                ("SemanticSegmentationStep", "suffix", "/../../escape"),
                ("SemanticSegmentationStep", "suffix", "\\..\\escape"),
                ("SemanticSegmentationStep", "suffix", "C:escape"),
                ("SemanticSegmentationStep", "suffix", ".."),
                ("SemanticSegmentationStep", "suffix", "_ok\x00"),
                ("SemanticSegmentationStep", "suffix", ["/../x"]),
                ("RasterToVectorStep", "output_format", "/../../escape.geojson"),
                ("RasterToVectorStep", "output_format", "\\..\\escape.gpkg"),
                ("RasterToVectorStep", "output_format", "C:.geojson"),
                ("RasterToVectorStep", "output_format", ["/../x.geojson"]),
                ("RegularizeVectorStep", "output_format", "/../../escape.geojson"),
                ("RegularizeVectorStep", "output_format", "\\..\\escape.gpkg"),
                ("RegularizeVectorStep", "output_format", "C:.gpkg"),
                ("RegularizeVectorStep", "output_format", {"k": "/../x"}),
            ]
            for idx, (step_type, param, bad_val) in enumerate(bad_fragments):
                with self.subTest(step_type=step_type, param=param, bad_val=bad_val):
                    steps = [{"type": step_type, param: bad_val}]
                    cfg = json.dumps({"name": f"frag_{idx}", "steps": steps})
                    val = json.loads(tools.validate_pipeline(cfg))
                    self.assertFalse(val["valid"])
                    self.assertTrue(
                        any("Access denied" in e for e in val["errors"]),
                        val["errors"],
                    )
                    out_cfg = f"configs/frag_{idx}.json"
                    built = json.loads(
                        tools.build_pipeline_config(
                            steps=steps, name=f"frag_{idx}", output_path=out_cfg
                        )
                    )
                    self.assertFalse(built["valid"])
                    self.assertFalse((Path(ws) / out_cfg).exists())
                    with self.assertRaises(ValueError):
                        tools.run_pipeline(cfg, dry_run=True)

            valid_steps = [
                {
                    "type": "TemporalCompositeStep",
                    "name": "comp_ok",
                    "output_filename": "composite_2026.tif",
                },
                {
                    "type": "MosaicStep",
                    "name": "mos_ok",
                    "output_filename": "mosaic_out.tif",
                },
                {"type": "CleanMaskStep", "name": "clean_ok", "suffix": "_mask"},
                {
                    "type": "RasterToVectorStep",
                    "name": "r2v_ok",
                    "output_format": ".geojson",
                },
                {
                    "type": "RegularizeVectorStep",
                    "name": "reg_none",
                    "output_format": None,
                },
            ]
            for step in valid_steps:
                with self.subTest(valid_step=step["name"]):
                    cfg = json.dumps({"name": step["name"], "steps": [step]})
                    val = json.loads(tools.validate_pipeline(cfg))
                    self.assertTrue(val["valid"], val["errors"])

            # Safe non-string fragments bypass Access denied and reach Pipeline.validate().
            non_str_safe = json.dumps(
                {
                    "name": "non_str_safe",
                    "steps": [{"type": "SpeckleFilterStep", "suffix": 5}],
                }
            )
            non_str_val = json.loads(tools.validate_pipeline(non_str_safe))
            self.assertFalse(non_str_val["valid"])
            self.assertFalse(
                any("Access denied" in e for e in non_str_val["errors"]),
                non_str_val["errors"],
            )
            self.assertTrue(
                any("suffix" in e for e in non_str_val["errors"]),
                non_str_val["errors"],
            )

    def _write_tiny_geotiff(self, path: Path) -> None:
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin

        data = np.zeros((1, 2, 2), dtype="uint8")
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_origin(0.0, 2.0, 1.0, 1.0),
        ) as dst:
            dst.write(data)

    def test_mosaic_cog_false_rejects_external_output_symlink(self):
        from geoai.agents.pipeline_tools import PipelineTools
        from geoai.pipeline import MosaicStep

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            in_dir = Path(ws) / "inputs"
            out_dir = Path(ws) / "outputs"
            in_dir.mkdir()
            out_dir.mkdir()
            in_tif = in_dir / "tile.tif"
            self._write_tiny_geotiff(in_tif)

            outside_target = Path(outside) / "target.tif"
            outside_target.write_bytes(b"ORIGINAL_OUTSIDE_CONTENT")
            link_path = out_dir / "link.tif"
            try:
                os.symlink(outside_target, link_path)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"Symlinks unavailable on this platform: {exc}")

            tools = PipelineTools(workspace_dir=ws)
            cfg = json.dumps(
                {
                    "name": "mos_symlink",
                    "steps": [
                        {
                            "type": "MosaicStep",
                            "output_filename": "link.tif",
                            "cog": False,
                        }
                    ],
                }
            )
            with self.assertRaisesRegex(ValueError, "Access denied"):
                tools.run_pipeline(
                    cfg, input_dir="inputs", output_dir="outputs", dry_run=True
                )

            step = MosaicStep(output_filename="link.tif", cog=False)
            step._confine_outputs = True
            step._allowed_input_roots = (os.path.realpath(ws),)
            with self.assertRaisesRegex(ValueError, "Access denied: output path"):
                step.process({"input_paths": [str(in_tif)], "output_dir": str(out_dir)})

            from geoai.pipeline import CloudMaskStep

            cloud_link = out_dir / "tile_cloudmask.tif"
            os.symlink(outside_target, cloud_link)
            cloud_step = CloudMaskStep(suffix="_cloudmask")
            cloud_step._confine_outputs = True
            with self.assertRaisesRegex(ValueError, "Access denied"):
                cloud_step.process(
                    {"input_path": str(in_tif), "output_dir": str(out_dir)}
                )

            self.assertEqual(outside_target.read_bytes(), b"ORIGINAL_OUTSIDE_CONTENT")

    def test_mosaic_cog_false_rejects_simulated_external_output_symlink(self):
        from geoai.agents.pipeline_tools import PipelineTools
        from geoai.pipeline import MosaicStep

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            in_dir = Path(ws) / "inputs"
            out_dir = Path(ws) / "outputs"
            in_dir.mkdir()
            out_dir.mkdir()
            in_tif = in_dir / "tile.tif"
            self._write_tiny_geotiff(in_tif)

            outside_target = Path(outside) / "target.tif"
            outside_target.write_bytes(b"ORIGINAL_OUTSIDE_CONTENT")
            link_path = os.path.normcase(os.path.abspath(str(out_dir / "link.tif")))

            real_realpath = os.path.realpath
            real_islink = os.path.islink

            def fake_realpath(p):
                if os.path.normcase(os.path.abspath(os.fspath(p))) == link_path:
                    return real_realpath(str(outside_target))
                return real_realpath(p)

            def fake_islink(p):
                if os.path.normcase(os.path.abspath(os.fspath(p))) == link_path:
                    return True
                return real_islink(p)

            tools = PipelineTools(workspace_dir=ws)
            cfg = json.dumps(
                {
                    "name": "mos_sim_symlink",
                    "steps": [
                        {
                            "type": "MosaicStep",
                            "output_filename": "link.tif",
                            "cog": False,
                        }
                    ],
                }
            )
            with (
                patch("os.path.realpath", side_effect=fake_realpath),
                patch("os.path.islink", side_effect=fake_islink),
            ):
                with self.assertRaisesRegex(ValueError, "Access denied"):
                    tools.run_pipeline(
                        cfg, input_dir="inputs", output_dir="outputs", dry_run=True
                    )
                step = MosaicStep(output_filename="link.tif", cog=False)
                step._confine_outputs = True
                step._allowed_input_roots = (os.path.realpath(ws),)
                with self.assertRaisesRegex(ValueError, "Access denied: output path"):
                    step.process(
                        {"input_paths": [str(in_tif)], "output_dir": str(out_dir)}
                    )

            self.assertEqual(outside_target.read_bytes(), b"ORIGINAL_OUTSIDE_CONTENT")

    def test_derived_output_steps_reject_simulated_external_symlink(self):
        from geoai.pipeline import (
            CleanMaskStep,
            CloudMaskStep,
            RasterToVectorStep,
            RegularizeVectorStep,
            SARFloodStep,
            SmoothVectorStep,
            SpeckleFilterStep,
        )

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            in_dir = Path(ws) / "inputs"
            out_dir = Path(ws) / "outputs"
            in_dir.mkdir()
            out_dir.mkdir()
            in_tif = in_dir / "scene.tif"
            in_vec = in_dir / "scene.geojson"
            in_tif.write_bytes(b"tif")
            in_vec.write_text('{"type":"FeatureCollection","features":[]}')

            outside_target = Path(outside) / "target.tif"
            outside_target.write_bytes(b"ORIGINAL_OUTSIDE_CONTENT")

            cases = [
                (
                    "cloud_mask",
                    CloudMaskStep(suffix="_cloudmask"),
                    {"input_path": str(in_tif), "output_dir": str(out_dir)},
                    out_dir / "scene_cloudmask.tif",
                ),
                (
                    "cloud_mask_confidence",
                    CloudMaskStep(suffix="_cloudmask", export_confidence=True),
                    {"input_path": str(in_tif), "output_dir": str(out_dir)},
                    out_dir / "scene_cloudmask_confidence.tif",
                ),
                (
                    "clean_mask",
                    CleanMaskStep(suffix="_clean"),
                    {"output_path": str(in_tif), "output_dir": str(out_dir)},
                    out_dir / "scene_clean.tif",
                ),
                (
                    "raster_to_vector",
                    RasterToVectorStep(output_format=".geojson"),
                    {"output_path": str(in_tif), "output_dir": str(out_dir)},
                    out_dir / "scene.geojson",
                ),
                (
                    "speckle_filter",
                    SpeckleFilterStep(suffix="_speckle"),
                    {"input_path": str(in_tif), "output_dir": str(out_dir)},
                    out_dir / "scene_speckle.tif",
                ),
                (
                    "sar_flood_raster",
                    SARFloodStep(suffix="_flood", export_vector=True),
                    {"input_path": str(in_tif), "output_dir": str(out_dir)},
                    out_dir / "scene_flood.tif",
                ),
                (
                    "sar_flood_vector",
                    SARFloodStep(suffix="_flood", export_vector=True),
                    {"input_path": str(in_tif), "output_dir": str(out_dir)},
                    out_dir / "scene_flood.gpkg",
                ),
                (
                    "regularize_vector",
                    RegularizeVectorStep(suffix="_reg", output_format=".geojson"),
                    {"vector_path": str(in_vec), "output_dir": str(out_dir)},
                    out_dir / "scene_reg.geojson",
                ),
                (
                    "smooth_vector",
                    SmoothVectorStep(suffix="_smooth", output_format=".geojson"),
                    {"vector_path": str(in_vec), "output_dir": str(out_dir)},
                    out_dir / "scene_smooth.geojson",
                ),
            ]

            real_realpath = os.path.realpath
            real_islink = os.path.islink

            for label, step, item, symlink_target in cases:
                step._confine_outputs = True
                with self.subTest(step=label):
                    link_norm = os.path.normcase(os.path.abspath(str(symlink_target)))

                    def fake_realpath(p, _ln=link_norm):
                        if os.path.normcase(os.path.abspath(os.fspath(p))) == _ln:
                            return real_realpath(str(outside_target))
                        return real_realpath(p)

                    def fake_islink(p, _ln=link_norm):
                        if os.path.normcase(os.path.abspath(os.fspath(p))) == _ln:
                            return True
                        return real_islink(p)

                    with (
                        patch("os.path.realpath", side_effect=fake_realpath),
                        patch("os.path.islink", side_effect=fake_islink),
                    ):
                        with self.assertRaisesRegex(ValueError, "Access denied"):
                            step.process(dict(item))

            self.assertEqual(outside_target.read_bytes(), b"ORIGINAL_OUTSIDE_CONTENT")

    def test_run_pipeline_confines_derived_output_symlink(self):
        """A sandboxed run must not write through a derived-name symlink."""
        from geoai.agents.pipeline_tools import PipelineTools

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            in_dir = Path(ws) / "inputs"
            out_dir = Path(ws) / "outputs"
            in_dir.mkdir()
            out_dir.mkdir()
            self._write_tiny_geotiff(in_dir / "tile.tif")
            outside_target = Path(outside) / "target.tif"
            outside_target.write_bytes(b"ORIGINAL_OUTSIDE_CONTENT")
            try:
                os.symlink(outside_target, out_dir / "tile.geojson")
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"Symlinks unavailable on this platform: {exc}")

            step = {"type": "RasterToVectorStep", "input_key": "input_path"}
            cfg = json.dumps({"name": "vectorize", "steps": [step]})
            result = json.loads(
                PipelineTools(workspace_dir=ws).run_pipeline(
                    cfg, input_dir="inputs", output_dir="outputs", dry_run=False
                )
            )
            self.assertFalse(result["success"])
            self.assertIn("Access denied", result["failed_items"][0]["error"])
            self.assertEqual(outside_target.read_bytes(), b"ORIGINAL_OUTSIDE_CONTENT")

    def test_run_pipeline_defaults_output_dir_to_input_dir(self):
        """Without output_dir, steps must not fall back to the working directory."""
        from geoai.agents.pipeline_tools import PipelineTools
        from geoai.pipeline import SemanticSegmentationStep

        seen = []

        def record(_self, item):
            """Record the output directory a step would write to."""
            seen.append(item.get("output_dir"))
            return item

        with tempfile.TemporaryDirectory() as ws:
            in_dir = Path(ws) / "inputs"
            in_dir.mkdir()
            self._write_tiny_geotiff(in_dir / "tile.tif")
            cfg = json.dumps(
                {
                    "name": "seg",
                    "steps": [
                        {"type": "SemanticSegmentationStep", "model_path": "m.pth"}
                    ],
                }
            )
            with (
                patch.object(SemanticSegmentationStep, "setup", lambda _self: None),
                patch.object(SemanticSegmentationStep, "process", record),
            ):
                result = json.loads(
                    PipelineTools(workspace_dir=ws).run_pipeline(
                        cfg, input_dir="inputs", dry_run=False
                    )
                )
            self.assertTrue(result["success"], result)
            self.assertEqual(seen, [os.path.realpath(in_dir)])

    def test_confined_shapefile_rejects_sidecar_symlink(self):
        """A shapefile's companion files must be contained like the .shp."""
        from geoai.pipeline import _validate_output_path_containment

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            shp = os.path.join(ws, "tile.shp")
            _validate_output_path_containment(ws, shp)
            target = Path(outside) / "target"
            target.write_bytes(b"ORIGINAL_OUTSIDE_CONTENT")
            for ext in (".dbf", ".shx", ".prj", ".cpg", ".DBF"):
                with self.subTest(ext=ext):
                    link = Path(ws) / f"tile{ext}"
                    try:
                        os.symlink(target, link)
                    except (OSError, NotImplementedError) as exc:
                        self.skipTest(f"Symlinks unavailable: {exc}")
                    with self.assertRaisesRegex(ValueError, "Access denied"):
                        _validate_output_path_containment(ws, shp)
                    # Single-file formats ignore shapefile companions.
                    _validate_output_path_containment(
                        ws, os.path.join(ws, "tile.geojson")
                    )
                    link.unlink()
            # Other files sharing the stem, such as a linked input, are fine.
            try:
                os.symlink(target, Path(ws) / "tile.tif")
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"Symlinks unavailable: {exc}")
            _validate_output_path_containment(ws, shp)

    def test_run_pipeline_refuses_to_overwrite_inputs(self):
        """A sandboxed step must not write over any of the run's input files."""
        from geoai.agents.pipeline_tools import PipelineTools

        cases = [("", ["a.tif"]), ("_mask", ["a.tif", "a_mask.tif"])]
        for suffix, names in cases:
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as ws:
                in_dir = Path(ws) / "inputs"
                in_dir.mkdir()
                for name in names:
                    self._write_tiny_geotiff(in_dir / name)
                before = {name: (in_dir / name).read_bytes() for name in names}
                step = {
                    "type": "SemanticSegmentationStep",
                    "model_path": "m.pth",
                    "suffix": suffix,
                }
                cfg = json.dumps({"name": "seg", "steps": [step]})
                with patch.dict(
                    sys.modules, {"geoai.train": MagicMock(name="geoai.train")}
                ):
                    result = json.loads(
                        PipelineTools(workspace_dir=ws).run_pipeline(
                            cfg, input_dir="inputs", dry_run=False
                        )
                    )
                self.assertFalse(result["success"])
                self.assertIn(
                    "would overwrite an input", result["failed_items"][0]["error"]
                )
                for name, content in before.items():
                    self.assertEqual((in_dir / name).read_bytes(), content)

    def test_run_pipeline_mosaic_checks_directory_inputs(self):
        """A sandboxed mosaic must check each raster it finds in a directory."""
        from geoai.agents.pipeline_tools import PipelineTools
        from geoai.pipeline import MosaicStep

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            in_dir = Path(ws) / "inputs"
            out_dir = Path(ws) / "outputs"
            in_dir.mkdir()
            out_dir.mkdir()
            self._write_tiny_geotiff(in_dir / "tile.tif")
            self._write_tiny_geotiff(out_dir / "ready.tif")
            outside_tif = Path(outside) / "other.tif"
            self._write_tiny_geotiff(outside_tif)

            step = {"type": "MosaicStep", "input_key": "output_dir", "cog": False}
            cfg = json.dumps({"name": "mosaic", "steps": [step]})

            def run(**kwargs):
                """Run the mosaic without GDAL and return the parsed result."""
                tools = PipelineTools(workspace_dir=ws, **kwargs)
                with patch(
                    "geoai.utils.raster.mosaic_geotiffs", side_effect=ImportError
                ):
                    return json.loads(
                        tools.run_pipeline(
                            cfg, input_dir="inputs", output_dir="outputs", dry_run=False
                        )
                    )

            # Rasters inside the workspace still work
            self.assertTrue(run()["success"])
            mosaic = out_dir / "mosaic.tif"
            self.assertTrue(mosaic.is_file())
            mosaic.unlink()

            link = out_dir / "linked.tif"
            try:
                os.symlink(outside_tif, link)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"Symlinks unavailable on this platform: {exc}")

            result = run()
            self.assertFalse(result["success"])
            self.assertIn("Access denied", result["failed_items"][0]["error"])
            self.assertFalse(mosaic.exists())

            # The check must come before the GDAL code path, and cover path lists
            confined = MosaicStep(cog=False)
            confined._confine_outputs = True
            confined._allowed_input_roots = (os.path.realpath(ws),)
            with patch("geoai.utils.raster.mosaic_geotiffs") as gdal_mosaic:
                for source in (str(out_dir), [str(link)]):
                    with self.assertRaisesRegex(ValueError, "Access denied"):
                        confined.process(
                            {"input_paths": source, "output_dir": str(out_dir)}
                        )
                gdal_mosaic.assert_not_called()

            # A link into an explicitly allowed root is fine
            self.assertTrue(run(allowed_roots=[outside])["success"])

    def test_sandbox_checks_vrt_sources(self):
        """A VRT may only refer to files inside the allowed roots."""
        import rasterio
        from geoai.agents.pipeline_tools import PipelineTools
        from geoai.pipeline import MosaicStep

        def vrt(source, attributes=""):
            """Return VRT text whose only source is *source*."""
            return (
                '<VRTDataset rasterXSize="2" rasterYSize="2">'
                '<VRTRasterBand dataType="Byte" band="1"><SimpleSource>'
                f"<SourceFilename{attributes}>{source}</SourceFilename>"
                "<SourceBand>1</SourceBand></SimpleSource></VRTRasterBand></VRTDataset>"
            )

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as outside,
        ):
            in_dir = Path(ws) / "inputs"
            in_dir.mkdir()
            data_dir = Path(ws) / "data"
            data_dir.mkdir()
            inside_tif = data_dir / "inside.tif"
            self._write_tiny_geotiff(inside_tif)
            outside_tif = Path(outside) / "outside.tif"
            self._write_tiny_geotiff(outside_tif)
            tile = in_dir / "tile.tif"
            relative = ' relativeToVRT="1"'
            cfg = json.dumps({"name": "glob", "steps": [{"type": "GlobStep"}]})

            def run(**kwargs):
                """Dry-run a sandboxed pipeline over the inputs directory."""
                tools = PipelineTools(workspace_dir=ws, **kwargs)
                return json.loads(tools.run_pipeline(cfg, input_dir="inputs"))

            allowed = {
                "absolute": vrt(inside_tif),
                "relative": vrt("../data/inside.tif", relative),
            }
            for label, text in allowed.items():
                with self.subTest(allowed=label):
                    tile.write_text(text)
                    with rasterio.open(tile) as src:
                        self.assertEqual(src.driver, "VRT")
                        src.read(1)
                    self.assertEqual(run()["matched_count"], 1)

            nested = data_dir / "nested.vrt"
            nested.write_text(vrt(outside_tif))
            to_outside = os.path.relpath(
                os.path.realpath(outside_tif), os.path.realpath(in_dir)
            )
            denied = {
                "absolute": vrt(outside_tif),
                "relative": vrt(to_outside, relative),
                "nested": vrt(nested),
                "url": vrt("/vsicurl/https://example.com/a.tif"),
                "missing": vrt(data_dir / "missing.tif"),
                "attribute": vrt("").replace(
                    "<SimpleSource>", f'<SimpleSource SourceFilename="{outside_tif}">'
                ),
                "geolocation": vrt(inside_tif).replace(
                    "<VRTRasterBand",
                    '<Metadata domain="GEOLOCATION"><MDI key="X_DATASET">'
                    f"{outside_tif}</MDI></Metadata><VRTRasterBand",
                ),
                "malformed": vrt(inside_tif)[:-1],
                "doctype": "<!DOCTYPE a>" + vrt(inside_tif),
                "vector": (
                    '<OGRVRTDataSource><OGRVRTLayer name="a"><SrcDataSource>'
                    f"{outside_tif}</SrcDataSource></OGRVRTLayer></OGRVRTDataSource>"
                ),
            }
            for label, text in denied.items():
                with self.subTest(denied=label):
                    tile.write_text(text)
                    with self.assertRaisesRegex(ValueError, "Access denied"):
                        run()

            # An explicitly allowed root is fine, including for nested files
            tile.write_text(vrt(nested))
            self.assertEqual(run(allowed_roots=[outside])["matched_count"], 1)

            # Files a step finds itself, and paths in its config, are checked too
            step = MosaicStep(cog=False)
            step._confine_outputs = True
            step._allowed_input_roots = (os.path.realpath(ws),)
            with self.assertRaisesRegex(ValueError, "refers to"):
                step.process({"input_paths": str(in_dir), "output_dir": ws})
            mask_cfg = {"type": "MosaicStep", "mask_file": "inputs/tile.tif"}
            result = json.loads(
                PipelineTools(workspace_dir=ws).validate_pipeline(
                    json.dumps({"name": "mask", "steps": [mask_cfg]})
                )
            )
            self.assertFalse(result["valid"])
            self.assertIn("refers to", " ".join(result["errors"]))

    def test_direct_pipeline_use_is_not_confined(self):
        """Outside PipelineTools, users may pick any output path or symlink."""
        from geoai.pipeline import MosaicStep, Pipeline

        with (
            tempfile.TemporaryDirectory() as ws,
            tempfile.TemporaryDirectory() as elsewhere,
        ):
            in_tif = Path(ws) / "tile.tif"
            self._write_tiny_geotiff(in_tif)
            out_dir = Path(ws) / "outputs"
            out_dir.mkdir()
            item = {"input_paths": [str(in_tif)], "output_dir": str(out_dir)}

            absolute = Path(elsewhere) / "mosaic.tif"
            step = MosaicStep(output_filename=str(absolute), cog=False)
            result = Pipeline([step], quiet=True).run(items=[dict(item)])
            self.assertEqual(result.failed, [])
            self.assertTrue(absolute.is_file())

            linked = Path(elsewhere) / "linked.tif"
            try:
                os.symlink(linked, out_dir / "link.tif")
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"Symlinks unavailable on this platform: {exc}")
            step = MosaicStep(output_filename="link.tif", cog=False)
            result = Pipeline([step], quiet=True).run(items=[dict(item)])
            self.assertEqual(result.failed, [])
            self.assertTrue(linked.is_file())


class TestGeoAIWorkflowAgent(unittest.TestCase):
    """Tests for GeoAIWorkflowAgent tool composition with stubbed strands/boto3."""

    def test_workflow_agent_composes_all_tool_groups(self):
        stubs = _build_agent_stubs()
        saved = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k.startswith("geoai.agents")
        }
        try:
            with patch.dict(sys.modules, stubs):
                agents_pkg = importlib.import_module("geoai.agents")
                self.assertTrue(hasattr(agents_pkg, "GeoAIWorkflowAgent"))
                self.assertTrue(hasattr(agents_pkg, "PipelineTools"))

                with tempfile.TemporaryDirectory() as ws:
                    agent = agents_pkg.GeoAIWorkflowAgent(
                        model="llama3.1",
                        workspace_dir=ws,
                        include_map_tools=True,
                    )
                    self.assertEqual(agent.workspace_dir, os.path.realpath(ws))
                    self.assertIsNotNone(agent.stac_tools)
                    self.assertIsNotNone(agent.data_tools)
                    self.assertIsNotNone(agent.pipeline_tools)
                    self.assertIsNotNone(agent.map_tools)

                    tool_names = {fn.__name__ for fn in agent.registered_tools}
                    # STAC, Data, Pipeline, and Map tools all registered
                    self.assertIn("search_items", tool_names)
                    self.assertIn("inspect_raster", tool_names)
                    self.assertIn("validate_pipeline", tool_names)
                    self.assertIn("run_pipeline", tool_names)
                    self.assertIn("add_basemap", tool_names)

                    self.assertEqual(agent.ask("hello"), "echo:hello")

                    # Headless mode without map tools
                    headless = agents_pkg.GeoAIWorkflowAgent(
                        model="llama3.1",
                        workspace_dir=ws,
                        include_map_tools=False,
                    )
                    self.assertIsNone(headless.map_tools)
                    headless_names = {fn.__name__ for fn in headless.registered_tools}
                    self.assertIn("run_pipeline", headless_names)
                    self.assertNotIn("add_basemap", headless_names)
        finally:
            for k in list(sys.modules):
                if k.startswith("geoai.agents"):
                    sys.modules.pop(k, None)
            sys.modules.update(saved)


class TestAgentKwargsForwarding(unittest.TestCase):
    """GeoAgent, STACAgent and CatalogAgent forward **kwargs to strands.Agent."""

    @classmethod
    def setUpClass(cls):
        try:
            import pandas  # noqa: F401
        except ImportError:
            pass

    def test_agents_forward_kwargs(self):
        saved = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k.startswith("geoai.agents")
        }
        try:
            with patch.dict(sys.modules, _build_agent_stubs()):
                agents = importlib.import_module("geoai.agents")
                for cls, extra in (
                    (agents.GeoAgent, {}),
                    (agents.STACAgent, {}),
                    (agents.CatalogAgent, {"catalog_df": MagicMock()}),
                ):
                    with self.subTest(agent=cls.__name__):
                        handler, session_manager = object(), object()
                        agent = cls(
                            model="llama3.1",
                            callback_handler=handler,
                            session_manager=session_manager,
                            **extra,
                        )
                        self.assertIs(agent.callback_handler, handler)
                        self.assertIs(
                            agent.agent_kwargs.get("session_manager"),
                            session_manager,
                        )
                        default = cls(model="llama3.1", **extra)
                        self.assertIn("callback_handler", default.agent_kwargs)
                        self.assertIsNone(default.agent_kwargs["callback_handler"])
                        self.assertIsNone(default.callback_handler)
        finally:
            for k in list(sys.modules):
                if k.startswith("geoai.agents"):
                    sys.modules.pop(k, None)
            sys.modules.update(saved)

    def test_ui_send_preserves_caller_callback(self):
        saved = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k.startswith("geoai.agents")
        }
        try:
            stubs = _build_agent_stubs()
            stubs["leafmap.maplibregl"].Map = MagicMock
            stubs["ipywidgets"].__getattr__ = lambda _name: MagicMock

            with patch.dict(sys.modules, stubs):
                agents = importlib.import_module("geoai.agents")
                for cls, method_name, return_val in (
                    (agents.GeoAgent, "ask", "ok"),
                    (agents.STACAgent, "search_and_get_first_item", None),
                ):
                    with self.subTest(agent=cls.__name__):
                        events = []

                        def user_cb(**kwargs):
                            events.append((agent._ui.status.value, kwargs))

                        agent = cls(model="llama3.1", callback_handler=user_cb)
                        agent.show_ui()
                        on_send = agent._ui.btn_send.on_click.call_args[0][0]
                        agent._ui.inp.value = "find imagery"

                        def _fake_call(_text):
                            agent.callback_handler(
                                current_tool_use={"name": "search_stac"}
                            )
                            return return_val

                        with patch.object(agent, method_name, side_effect=_fake_call):
                            on_send()

                        self.assertEqual(len(events), 1)
                        status_at_cb, payload = events[0]
                        self.assertIn("Search Stac", status_at_cb)
                        self.assertEqual(
                            payload, {"current_tool_use": {"name": "search_stac"}}
                        )
                        self.assertIs(agent.callback_handler, user_cb)
        finally:
            for k in list(sys.modules):
                if k.startswith("geoai.agents"):
                    sys.modules.pop(k, None)
            sys.modules.update(saved)


if __name__ == "__main__":
    unittest.main()
