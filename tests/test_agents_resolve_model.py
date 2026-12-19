"""Tests for ``_resolve_model`` keyword override handling in ``geoai.agents.geo_agents``."""

import importlib
import os
import sys
import types
import unittest
from unittest.mock import patch


class _StubModel:
    """Minimal stand-in for provider model instances."""

    def __init__(self, model_id="default", client_args=None, **kwargs):
        self.config = {"model_id": model_id}
        self.client_args = dict(client_args or {})
        self.extra_kwargs = kwargs


class _StubOllamaModel(_StubModel):
    def __init__(
        self,
        host="http://localhost:11434",
        model_id="llama3.1",
        client_args=None,
        **kwargs,
    ):
        super().__init__(model_id=model_id, client_args=client_args, **kwargs)
        self.host = host


class _StubOpenAIModel(_StubModel):
    pass


class _StubAnthropicModel(_StubModel):
    pass


class _StubGeminiModel(_StubModel):
    pass


class _StubBedrockModel:
    def __init__(
        self,
        model_id="bedrock",
        region_name=None,
        boto_session=None,
        boto_client_config=None,
        **kwargs,
    ):
        self.config = {"model_id": model_id, **kwargs}
        self.region_name = region_name
        self.boto_session = boto_session
        self.boto_client_config = boto_client_config
        self.extra_kwargs = kwargs


def _passthrough_tool(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]

    def _decorator(fn):
        return fn

    return _decorator


def _build_strands_stubs() -> dict[str, types.ModuleType]:
    """Create lightweight ``strands`` module stubs so ``geo_agents`` imports without optional deps."""
    strands_mod = types.ModuleType("strands")
    strands_mod.Agent = object
    strands_mod.tool = _passthrough_tool

    models_mod = types.ModuleType("strands.models")
    models_mod.BedrockModel = _StubBedrockModel

    ollama_mod = types.ModuleType("strands.models.ollama")
    ollama_mod.OllamaModel = _StubOllamaModel

    openai_mod = types.ModuleType("strands.models.openai")
    openai_mod.OpenAIModel = _StubOpenAIModel

    anthropic_mod = types.ModuleType("strands.models.anthropic")
    anthropic_mod.AnthropicModel = _StubAnthropicModel

    gemini_mod = types.ModuleType("strands.models.gemini")
    gemini_mod.GeminiModel = _StubGeminiModel

    return {
        "strands": strands_mod,
        "strands.models": models_mod,
        "strands.models.ollama": ollama_mod,
        "strands.models.openai": openai_mod,
        "strands.models.anthropic": anthropic_mod,
        "strands.models.gemini": gemini_mod,
    }


class TestResolveModelKeywordOverrides(unittest.TestCase):
    """Verify ``_resolve_model`` allows overriding ``host`` and ``model_id`` via ``model_args``."""

    @classmethod
    def setUpClass(cls):
        modules_patcher = patch.dict(sys.modules, _build_strands_stubs())
        modules_patcher.start()
        cls.addClassCleanup(modules_patcher.stop)

        for mod_name in (
            "geoai.agents.geo_agents",
            "geoai.agents.catalog_tools",
            "geoai.agents.data_tools",
            "geoai.agents.map_tools",
            "geoai.agents.pipeline_tools",
            "geoai.agents.stac_tools",
        ):
            sys.modules.pop(mod_name, None)

        cls.geo_agents = importlib.import_module("geoai.agents.geo_agents")

    def setUp(self):
        env_patcher = patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-openai-key",
                "ANTHROPIC_API_KEY": "test-anthropic-key",
                "GOOGLE_API_KEY": "test-google-key",
                "MINIMAX_API_KEY": "test-minimax-key",
            },
        )
        env_patcher.start()
        self.addCleanup(env_patcher.stop)

    def test_ollama_string_host_override(self):
        """Passing ``host`` in ``model_args`` for an Ollama string must not raise TypeError."""
        model_args = {"host": "http://remote:11434", "temperature": 0.2}
        factory = self.geo_agents._resolve_model("llama3.1", model_args)
        result = factory()
        self.assertIsInstance(result, self.geo_agents.OllamaModel)
        self.assertEqual(result.host, "http://remote:11434")
        self.assertEqual(result.config["model_id"], "llama3.1")
        self.assertEqual(result.extra_kwargs, {"temperature": 0.2})
        self.assertEqual(
            model_args, {"host": "http://remote:11434", "temperature": 0.2}
        )

    def test_ollama_string_model_id_override(self):
        """Passing ``model_id`` in ``model_args`` for an Ollama string must not raise TypeError."""
        model_args = {"model_id": "llama3.2:latest"}
        factory = self.geo_agents._resolve_model("llama3.1", model_args)
        result = factory()
        self.assertIsInstance(result, self.geo_agents.OllamaModel)
        self.assertEqual(result.host, "http://localhost:11434")
        self.assertEqual(result.config["model_id"], "llama3.2:latest")
        self.assertEqual(result.extra_kwargs, {})
        self.assertEqual(model_args, {"model_id": "llama3.2:latest"})

    def test_ollama_instance_host_and_model_id_override(self):
        """Passing ``host`` or ``model_id`` for an OllamaModel instance overrides without TypeError."""
        inst = self.geo_agents.OllamaModel(
            model_id="llama3.1",
            host="http://localhost:11434",
            client_args={"timeout": 30},
        )
        model_args = {"host": "http://remote:11434", "model_id": "qwen2.5:7b"}
        factory = self.geo_agents._resolve_model(inst, model_args)
        result = factory()
        self.assertIsInstance(result, self.geo_agents.OllamaModel)
        self.assertEqual(result.host, "http://remote:11434")
        self.assertEqual(result.config["model_id"], "qwen2.5:7b")
        self.assertEqual(result.client_args, {"timeout": 30})
        self.assertEqual(
            model_args, {"host": "http://remote:11434", "model_id": "qwen2.5:7b"}
        )

    def test_minimax_string_model_id_override(self):
        """Passing ``model_id`` for a MiniMax string overrides without TypeError."""
        model_args = {"model_id": "MiniMax-M2"}
        factory = self.geo_agents._resolve_model("MiniMax-M1", model_args)
        result = factory()
        self.assertIsInstance(result, _StubOpenAIModel)
        self.assertEqual(result.config["model_id"], "MiniMax-M2")
        self.assertEqual(result.client_args["base_url"], "https://api.minimax.io/v1")
        self.assertEqual(model_args, {"model_id": "MiniMax-M2"})

        default_args = {"temperature": 0.1}
        default_result = self.geo_agents._resolve_model("MiniMax-M1", default_args)()
        self.assertEqual(default_result.config["model_id"], "MiniMax-M1")
        self.assertEqual(default_result.extra_kwargs, {"temperature": 0.1})
        self.assertEqual(default_args, {"temperature": 0.1})

    def test_bedrock_and_fallback_string_model_id_override(self):
        """Passing ``model_id`` for Bedrock or fallback strings overrides without TypeError."""
        for model_str in (
            "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            "custom-model",
        ):
            with self.subTest(model_str=model_str):
                model_args = {"model_id": "override-id"}
                factory = self.geo_agents._resolve_model(model_str, model_args)
                result = factory()
                self.assertIsInstance(result, _StubBedrockModel)
                self.assertEqual(result.config["model_id"], "override-id")
                self.assertEqual(model_args, {"model_id": "override-id"})

    def test_provider_instances_model_id_override(self):
        """Passing ``model_id`` for OpenAI, Anthropic, Gemini, and Bedrock instances overrides without TypeError."""
        for cls in (
            _StubOpenAIModel,
            _StubAnthropicModel,
            _StubGeminiModel,
            _StubBedrockModel,
        ):
            with self.subTest(cls=cls.__name__):
                inst = cls("orig-id")
                model_args = {"model_id": "new-id"}
                factory = self.geo_agents._resolve_model(inst, model_args)
                result = factory()
                self.assertIsInstance(result, cls)
                self.assertEqual(result.config["model_id"], "new-id")
                self.assertEqual(model_args, {"model_id": "new-id"})


if __name__ == "__main__":
    unittest.main()
