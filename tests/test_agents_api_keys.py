"""Credential handling in model factories without optional agent dependencies."""

import ast
from copy import deepcopy
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


class TestModelApiKeys(unittest.TestCase):
    """Execute the real factory bodies with mocked model constructors."""

    def setUp(self):
        """Load factory bodies with mocked model constructors."""
        source = Path(__file__).resolve().parents[1] / "geoai/agents/geo_agents.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        names = {
            "_has_key",
            "create_openai_model",
            "create_anthropic_model",
            "create_gemini_model",
            "create_minimax_model",
            "create_vllm_model",
        }
        functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        module = ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                )
            ]
            + functions,
            type_ignores=[],
        )
        self.constructors = {
            "OpenAIModel": Mock(),
            "AnthropicModel": Mock(),
            "GeminiModel": Mock(),
        }
        self.namespace = {"os": os, **self.constructors}
        exec(
            compile(ast.fix_missing_locations(module), str(source), "exec"),
            self.namespace,
        )

    def check_keys(self, options, expected=None, environment=None):
        """Check credential resolution for all model providers."""
        for provider, constructor, env_name in (
            ("openai", "OpenAIModel", "OPENAI_API_KEY"),
            ("anthropic", "AnthropicModel", "ANTHROPIC_API_KEY"),
            ("gemini", "GeminiModel", "GOOGLE_API_KEY"),
            ("minimax", "OpenAIModel", "MINIMAX_API_KEY"),
        ):
            with self.subTest(provider=provider):
                self.constructors[constructor].reset_mock()
                env = {env_name: environment} if environment is not None else {}
                factory = self.namespace[f"create_{provider}_model"]
                with patch.dict(os.environ, env, clear=True):
                    if expected is None:
                        with self.assertRaisesRegex(ValueError, env_name):
                            factory(**deepcopy(options))
                        self.constructors[constructor].assert_not_called()
                    else:
                        result = factory(**deepcopy(options))
                        model = self.constructors[constructor]
                        self.assertIs(result, model.return_value)
                        self.assertEqual(
                            model.call_args.kwargs["client_args"]["api_key"], expected
                        )

    def test_client_key_without_environment(self):
        """Client key without environment."""
        self.check_keys({"client_args": {"api_key": "client-key"}}, "client-key")

    def test_client_key_takes_precedence(self):
        """Client key takes precedence."""
        self.check_keys(
            {"client_args": {"api_key": "client-key"}, "api_key": "explicit-key"},
            "client-key",
            environment="env-key",
        )

    def test_explicit_key_without_environment(self):
        """Explicit key without environment."""
        self.check_keys({"api_key": "explicit-key"}, "explicit-key")

    def test_environment_fallback(self):
        """Environment fallback."""
        self.check_keys({"client_args": {}}, "env-key", environment="env-key")

    def test_openai_default_model_disables_reasoning(self):
        """Use gpt-6-luna without reasoning when no model is specified."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}, clear=True):
            self.namespace["create_openai_model"]()

        self.constructors["OpenAIModel"].assert_called_once_with(
            client_args={"api_key": "env-key"},
            model_id="gpt-6-luna",
            params={"reasoning_effort": "none"},
        )

    def test_openai_default_model_copies_and_keeps_params(self):
        """Keep caller params without mutating them when adding reasoning."""
        params = {"temperature": 0}

        with patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}, clear=True):
            self.namespace["create_openai_model"](params=params)

        self.assertEqual(params, {"temperature": 0})
        passed_params = self.constructors["OpenAIModel"].call_args.kwargs["params"]
        self.assertIsNot(passed_params, params)
        self.assertEqual(
            passed_params,
            {"temperature": 0, "reasoning_effort": "none"},
        )

    def test_openai_default_model_keeps_explicit_reasoning_effort(self):
        """Keep an explicit reasoning effort for gpt-6-luna."""
        params = {"reasoning_effort": "low"}

        with patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}, clear=True):
            self.namespace["create_openai_model"](params=params)

        self.assertEqual(params, {"reasoning_effort": "low"})
        passed_params = self.constructors["OpenAIModel"].call_args.kwargs["params"]
        self.assertIsNot(passed_params, params)
        self.assertEqual(passed_params, params)

    def test_openai_dated_snapshot_disables_reasoning(self):
        """Turn reasoning off for a dated gpt-6-luna snapshot too."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}, clear=True):
            self.namespace["create_openai_model"](model_id="gpt-6-luna-2026-10-14")

        self.assertEqual(
            self.constructors["OpenAIModel"].call_args.kwargs["params"],
            {"reasoning_effort": "none"},
        )

    def test_openai_other_model_does_not_add_params(self):
        """Leave params unset for OpenAI models other than gpt-6-luna."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}, clear=True):
            self.namespace["create_openai_model"](model_id="gpt-6.2-sol")

        self.assertNotIn("params", self.constructors["OpenAIModel"].call_args.kwargs)

    def test_missing_key(self):
        """Missing key."""
        self.check_keys({"client_args": {}})

    def test_null_client_key_with_environment(self):
        """Null client key with environment."""
        self.check_keys(
            {"client_args": {"api_key": None}}, "env-key", environment="env-key"
        )

    def test_null_client_key_without_environment(self):
        """Null client key without environment."""
        self.check_keys({"client_args": {"api_key": None}})

    def test_empty_client_key_without_environment(self):
        """Empty client key without environment."""
        self.check_keys({"client_args": {"api_key": ""}})

    def test_empty_client_key_with_environment(self):
        """Use the environment key when the client key is empty."""
        self.check_keys(
            {"client_args": {"api_key": ""}}, "env-key", environment="env-key"
        )

    def test_anthropic_token_preserves_null_key(self):
        """Keep token authentication with explicit, environment, or absent keys."""
        for explicit, environment in (
            (None, None),
            ("explicit-key", None),
            (None, "env-key"),
        ):
            with self.subTest(explicit=explicit, environment=environment):
                env = {"ANTHROPIC_API_KEY": environment} if environment else {}
                options = {"api_key": None, "auth_token": "token"}
                with patch.dict(os.environ, env, clear=True):
                    result = self.namespace["create_anthropic_model"](
                        api_key=explicit, client_args=options
                    )
                model = self.constructors["AnthropicModel"]
                self.assertIs(result, model.return_value)
                self.assertEqual(
                    model.call_args.kwargs["client_args"],
                    {"api_key": None, "auth_token": "token"},
                )

    def test_gemini_vertexai_preserves_keyless_config(self):
        """Preserve Vertex AI keyless config across explicit, env, or absent keys."""
        for explicit, environment in (
            (None, None),
            ("explicit-key", None),
            (None, "env-key"),
        ):
            with self.subTest(explicit=explicit, environment=environment):
                self.constructors["GeminiModel"].reset_mock()
                env = {"GOOGLE_API_KEY": environment} if environment else {}
                options = {"vertexai": True, "api_key": None}
                with patch.dict(os.environ, env, clear=True):
                    result = self.namespace["create_gemini_model"](
                        api_key=explicit, client_args=options
                    )
                model = self.constructors["GeminiModel"]
                self.assertIs(result, model.return_value)
                self.assertEqual(
                    model.call_args.kwargs["client_args"],
                    {"vertexai": True, "api_key": None},
                )

        # Vertex AI without api_key in client_args skips GOOGLE_API_KEY lookup,
        # while an explicit api_key (Vertex AI Express mode) is still honored.
        for explicit, environment, expected_args in (
            (None, None, {"vertexai": True}),
            (None, "env-key", {"vertexai": True}),
            ("explicit-key", None, {"vertexai": True, "api_key": "explicit-key"}),
        ):
            with self.subTest(
                vertex_no_key=True, explicit=explicit, environment=environment
            ):
                self.constructors["GeminiModel"].reset_mock()
                env = {"GOOGLE_API_KEY": environment} if environment else {}
                with patch.dict(os.environ, env, clear=True):
                    result = self.namespace["create_gemini_model"](
                        api_key=explicit, client_args={"vertexai": True}
                    )
                model = self.constructors["GeminiModel"]
                self.assertIs(result, model.return_value)
                self.assertEqual(model.call_args.kwargs["client_args"], expected_args)

    def test_empty_explicit_and_env_key_for_gemini_and_minimax(self):
        """Treat empty explicit api_key and empty env var as missing for Gemini and MiniMax."""
        for provider, constructor, env_name in (
            ("gemini", "GeminiModel", "GOOGLE_API_KEY"),
            ("minimax", "OpenAIModel", "MINIMAX_API_KEY"),
        ):
            factory = self.namespace[f"create_{provider}_model"]
            with self.subTest(provider=provider, case="empty_explicit_with_env"):
                self.constructors[constructor].reset_mock()
                with patch.dict(os.environ, {env_name: "env-key"}, clear=True):
                    result = factory(api_key="", client_args={})
                model = self.constructors[constructor]
                self.assertIs(result, model.return_value)
                self.assertEqual(
                    model.call_args.kwargs["client_args"]["api_key"], "env-key"
                )
            with self.subTest(provider=provider, case="empty_explicit_without_env"):
                self.constructors[constructor].reset_mock()
                with (
                    patch.dict(os.environ, {}, clear=True),
                    self.assertRaisesRegex(ValueError, env_name),
                ):
                    factory(api_key="", client_args={})
                self.constructors[constructor].assert_not_called()
            with self.subTest(provider=provider, case="empty_env"):
                self.constructors[constructor].reset_mock()
                with (
                    patch.dict(os.environ, {env_name: ""}, clear=True),
                    self.assertRaisesRegex(ValueError, env_name),
                ):
                    factory(client_args={})
                self.constructors[constructor].assert_not_called()

    def test_empty_and_blank_keys_for_all_providers(self):
        """Treat empty or whitespace-only keys as missing for every provider."""
        for provider, constructor, env_name in (
            ("openai", "OpenAIModel", "OPENAI_API_KEY"),
            ("anthropic", "AnthropicModel", "ANTHROPIC_API_KEY"),
            ("gemini", "GeminiModel", "GOOGLE_API_KEY"),
            ("minimax", "OpenAIModel", "MINIMAX_API_KEY"),
        ):
            factory = self.namespace[f"create_{provider}_model"]
            for label, blank in (("empty", ""), ("blank", "   ")):
                with self.subTest(provider=provider, case=f"{label}_explicit_with_env"):
                    self.constructors[constructor].reset_mock()
                    with patch.dict(os.environ, {env_name: "env-key"}, clear=True):
                        result = factory(api_key=blank, client_args={})
                    model = self.constructors[constructor]
                    self.assertIs(result, model.return_value)
                    self.assertEqual(
                        model.call_args.kwargs["client_args"]["api_key"], "env-key"
                    )
                with self.subTest(
                    provider=provider, case=f"{label}_explicit_without_env"
                ):
                    self.constructors[constructor].reset_mock()
                    with (
                        patch.dict(os.environ, {}, clear=True),
                        self.assertRaisesRegex(ValueError, env_name),
                    ):
                        factory(api_key=blank, client_args={})
                    self.constructors[constructor].assert_not_called()
                with self.subTest(provider=provider, case=f"{label}_env"):
                    self.constructors[constructor].reset_mock()
                    with (
                        patch.dict(os.environ, {env_name: blank}, clear=True),
                        self.assertRaisesRegex(ValueError, env_name),
                    ):
                        factory(client_args={})
                    self.constructors[constructor].assert_not_called()
            with self.subTest(provider=provider, case="blank_client_key_with_env"):
                self.constructors[constructor].reset_mock()
                with patch.dict(os.environ, {env_name: "env-key"}, clear=True):
                    result = factory(client_args={"api_key": "   "})
                model = self.constructors[constructor]
                self.assertIs(result, model.return_value)
                self.assertEqual(
                    model.call_args.kwargs["client_args"]["api_key"], "env-key"
                )
            with self.subTest(provider=provider, case="blank_client_key_without_env"):
                self.constructors[constructor].reset_mock()
                with (
                    patch.dict(os.environ, {}, clear=True),
                    self.assertRaisesRegex(ValueError, env_name),
                ):
                    factory(client_args={"api_key": "   "})
                self.constructors[constructor].assert_not_called()

    def test_vllm_blank_client_key_is_treated_as_missing(self):
        """Treat None/empty client api_key as missing for vLLM, falling back to EMPTY."""
        factory = self.namespace["create_vllm_model"]
        cases = [
            ({"api_key": "my-token"}, {"api_key": None}, "my-token"),
            ({"api_key": "my-token"}, {"api_key": ""}, "my-token"),
            ({"api_key": "my-token"}, {"api_key": "   "}, "my-token"),
            ({}, {"api_key": ""}, "EMPTY"),
            ({}, {"api_key": None}, "EMPTY"),
            ({}, {"api_key": "   "}, "EMPTY"),
            ({"api_key": None}, {}, "EMPTY"),
            ({"api_key": ""}, {}, "EMPTY"),
            ({"api_key": "ignored"}, {"api_key": "explicit"}, "explicit"),
        ]
        for kwargs, client_args, expected in cases:
            with self.subTest(kwargs=kwargs, client_args=client_args):
                self.constructors["OpenAIModel"].reset_mock()
                with patch.dict(os.environ, {}, clear=True):
                    result = factory(**kwargs, client_args=client_args)
                model = self.constructors["OpenAIModel"]
                self.assertIs(result, model.return_value)
                self.assertEqual(
                    model.call_args.kwargs["client_args"],
                    {
                        "api_key": expected,
                        "base_url": "http://localhost:8000/v1",
                    },
                )


if __name__ == "__main__":
    unittest.main()
