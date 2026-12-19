"""Tests for ``_resolve_model`` keyword override handling in ``geoai.agents.geo_agents``."""

import ast
from pathlib import Path
from typing import Any, Callable, Optional
import unittest
from unittest.mock import Mock


class _StubModel:
    """Minimal stand-in for provider model instances."""

    def __init__(self, model_id, host=None, client_args=None):
        self.config = {"model_id": model_id}
        self.host = host
        self.client_args = client_args


class _StubOllamaModel(_StubModel):
    pass


class _StubOpenAIModel(_StubModel):
    pass


class _StubAnthropicModel(_StubModel):
    pass


class _StubGeminiModel(_StubModel):
    pass


class _StubBedrockModel(_StubModel):
    pass


class TestResolveModelKeywordOverrides(unittest.TestCase):
    """Verify ``_resolve_model`` allows overriding ``host`` and ``model_id`` via ``model_args``."""

    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "geoai/agents/geo_agents.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        names = {"_is_bedrock_model_id", "_resolve_model"}
        body_nodes = [
            node
            for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in names)
            or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "_BEDROCK_MODEL_PREFIXES"
                    for t in node.targets
                )
            )
        ]
        module = ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                )
            ]
            + body_nodes,
            type_ignores=[],
        )
        self.factories = {
            "create_ollama_model": Mock(
                side_effect=lambda host, model_id, **kw: (host, model_id, kw)
            ),
            "create_openai_model": Mock(
                side_effect=lambda model_id, **kw: (model_id, kw)
            ),
            "create_anthropic_model": Mock(
                side_effect=lambda model_id, **kw: (model_id, kw)
            ),
            "create_gemini_model": Mock(
                side_effect=lambda model_id, **kw: (model_id, kw)
            ),
            "create_bedrock_model": Mock(
                side_effect=lambda model_id, **kw: (model_id, kw)
            ),
            "create_minimax_model": Mock(
                side_effect=lambda model_id, **kw: (model_id, kw)
            ),
        }
        self.namespace = {
            "Any": Any,
            "Callable": Callable,
            "Optional": Optional,
            "OllamaModel": _StubOllamaModel,
            "OpenAIModel": _StubOpenAIModel,
            "AnthropicModel": _StubAnthropicModel,
            "GeminiModel": _StubGeminiModel,
            "BedrockModel": _StubBedrockModel,
            **self.factories,
        }
        exec(
            compile(ast.fix_missing_locations(module), str(source), "exec"),
            self.namespace,
        )
        self.resolve = self.namespace["_resolve_model"]

    def test_ollama_string_host_override(self):
        """Passing ``host`` in ``model_args`` for an Ollama string must not raise TypeError."""
        factory = self.resolve(
            "llama3.1", {"host": "http://remote:11434", "temperature": 0.2}
        )
        result = factory()
        self.assertEqual(
            result, ("http://remote:11434", "llama3.1", {"temperature": 0.2})
        )

    def test_ollama_string_model_id_override(self):
        """Passing ``model_id`` in ``model_args`` for an Ollama string must not raise TypeError."""
        factory = self.resolve("llama3.1", {"model_id": "llama3.2:latest"})
        result = factory()
        self.assertEqual(result, ("http://localhost:11434", "llama3.2:latest", {}))

    def test_ollama_instance_host_and_model_id_override(self):
        """Passing ``host`` or ``model_id`` for an OllamaModel instance overrides without TypeError."""
        inst = _StubOllamaModel("llama3.1", host="http://localhost:11434")
        factory = self.resolve(
            inst, {"host": "http://remote:11434", "model_id": "qwen2.5:7b"}
        )
        result = factory()
        self.assertEqual(
            result, ("http://remote:11434", "qwen2.5:7b", {"client_args": {}})
        )

    def test_minimax_string_model_id_override(self):
        """Passing ``model_id`` for a MiniMax string overrides without TypeError."""
        factory = self.resolve("MiniMax-M1", {"model_id": "MiniMax-M2"})
        result = factory()
        self.assertEqual(result, ("MiniMax-M2", {}))

    def test_bedrock_and_fallback_string_model_id_override(self):
        """Passing ``model_id`` for Bedrock or fallback strings overrides without TypeError."""
        for model_str in (
            "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            "custom-model",
        ):
            with self.subTest(model_str=model_str):
                factory = self.resolve(model_str, {"model_id": "override-id"})
                result = factory()
                self.assertEqual(result, ("override-id", {}))

    def test_provider_instances_model_id_override(self):
        """Passing ``model_id`` for OpenAI, Anthropic, and Gemini instances overrides without TypeError."""
        for cls in (_StubOpenAIModel, _StubAnthropicModel, _StubGeminiModel):
            with self.subTest(cls=cls.__name__):
                inst = cls("orig-id")
                factory = self.resolve(inst, {"model_id": "new-id"})
                result = factory()
                self.assertEqual(result, ("new-id", {"client_args": {}}))


if __name__ == "__main__":
    unittest.main()
