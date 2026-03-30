# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unit tests for MiniMaxModel integration in promptbench."""

import unittest
from unittest.mock import patch, MagicMock
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MOCK_TARGET = "openai.OpenAI"


class TestMiniMaxModelRegistration(unittest.TestCase):
    """Test that MiniMax models are properly registered in MODEL_LIST."""

    def test_minimax_models_in_supported_models(self):
        from promptbench.models import SUPPORTED_MODELS

        minimax_models = [
            "MiniMax-M2.7",
            "MiniMax-M2.7-highspeed",
            "MiniMax-M2.5",
            "MiniMax-M2.5-highspeed",
        ]
        for model_name in minimax_models:
            self.assertIn(model_name, SUPPORTED_MODELS)

    def test_minimax_model_class_in_model_list(self):
        from promptbench.models import MODEL_LIST
        from promptbench.models.models import MiniMaxModel

        self.assertIn(MiniMaxModel, MODEL_LIST)
        self.assertEqual(
            MODEL_LIST[MiniMaxModel],
            [
                "MiniMax-M2.7",
                "MiniMax-M2.7-highspeed",
                "MiniMax-M2.5",
                "MiniMax-M2.5-highspeed",
            ],
        )

    def test_minimax_model_list_method(self):
        from promptbench.models import LLMModel

        models = LLMModel.model_list()
        self.assertIn("MiniMax-M2.7", models)
        self.assertIn("MiniMax-M2.7-highspeed", models)

    def test_all_minimax_models_in_list(self):
        from promptbench.models import LLMModel

        models = LLMModel.model_list()
        for m in ["MiniMax-M2.7", "MiniMax-M2.7-highspeed", "MiniMax-M2.5", "MiniMax-M2.5-highspeed"]:
            self.assertIn(m, models)


class TestMiniMaxModelInit(unittest.TestCase):
    """Test MiniMaxModel initialization."""

    def test_init_with_api_key(self):
        from promptbench.models.models import MiniMaxModel

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt="You are helpful.",
            api_key="test-key",
        )
        self.assertEqual(model.model_name, "MiniMax-M2.7")
        self.assertEqual(model.max_new_tokens, 100)
        self.assertEqual(model.temperature, 0.5)
        self.assertEqual(model.api_key, "test-key")
        self.assertEqual(model.system_prompt, "You are helpful.")

    def test_init_with_none_api_key(self):
        from promptbench.models.models import MiniMaxModel

        model = MiniMaxModel(
            model_name="MiniMax-M2.5",
            max_new_tokens=50,
            temperature=0.7,
            system_prompt=None,
            api_key=None,
        )
        self.assertIsNone(model.api_key)
        self.assertIsNone(model.system_prompt)

    def test_init_default_system_prompt(self):
        from promptbench.models.models import MiniMaxModel

        model = MiniMaxModel(
            model_name="MiniMax-M2.7-highspeed",
            max_new_tokens=200,
            temperature=0.3,
            system_prompt=None,
            api_key="key",
        )
        self.assertIsNone(model.system_prompt)


class TestMiniMaxModelPredict(unittest.TestCase):
    """Test MiniMaxModel.predict() with mocked OpenAI client."""

    def _make_mock_response(self, content="Hello!", n=1):
        mock_choice = MagicMock()
        mock_choice.message.content = content
        mock_response = MagicMock()
        if n > 1:
            mock_response.choices = [MagicMock() for _ in range(n)]
            for i, c in enumerate(mock_response.choices):
                c.message.content = f"response_{i}"
        else:
            mock_response.choices = [mock_choice]
        return mock_response

    @patch(MOCK_TARGET)
    def test_predict_string_input(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            "Test response"
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        result = model.predict("Hello, how are you?")

        self.assertEqual(result, "Test response")
        mock_client.chat.completions.create.assert_called_once()
        call_kwargs = mock_client.chat.completions.create.call_args
        messages = call_kwargs.kwargs["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[1]["content"], "Hello, how are you?")

    @patch(MOCK_TARGET)
    def test_predict_dict_input(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            "Dict response"
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt="Be concise.",
            api_key="test-key",
        )
        result = model.predict({"role": "user", "content": "Hi"})

        self.assertEqual(result, "Dict response")

    @patch(MOCK_TARGET)
    def test_predict_list_input(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            "List response"
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        result = model.predict([{"role": "user", "content": "Hi"}])

        self.assertEqual(result, "List response")

    @patch(MOCK_TARGET)
    def test_temperature_clamping_zero(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response()
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.0,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertGreater(call_kwargs["temperature"], 0)
        self.assertLessEqual(call_kwargs["temperature"], 1.0)

    @patch(MOCK_TARGET)
    def test_temperature_clamping_above_one(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response()
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=2.0,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["temperature"], 1.0)

    @patch(MOCK_TARGET)
    def test_thinking_tag_stripping(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        content_with_think = "<think>Let me think about this...</think>\nActual answer here"
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            content_with_think
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        result = model.predict("test")

        self.assertEqual(result, "Actual answer here")

    @patch(MOCK_TARGET)
    def test_no_thinking_tags_passthrough(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response(
            "Normal response without thinking"
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        result = model.predict("test")

        self.assertEqual(result, "Normal response without thinking")

    @patch(MOCK_TARGET)
    def test_openai_client_base_url(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response()
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test")

        mock_openai_cls.assert_called_once_with(
            api_key="test-key",
            base_url="https://api.minimax.io/v1",
        )

    def test_predict_raises_without_api_key(self):
        from promptbench.models.models import MiniMaxModel

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key=None,
        )
        env = os.environ.copy()
        env.pop("MINIMAX_API_KEY", None)
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValueError):
                model.predict("test")

    @patch(MOCK_TARGET)
    def test_predict_uses_env_api_key(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response()
        mock_openai_cls.return_value = mock_client

        with patch.dict(os.environ, {"MINIMAX_API_KEY": "env-test-key"}):
            model = MiniMaxModel(
                model_name="MiniMax-M2.7",
                max_new_tokens=100,
                temperature=0.5,
                system_prompt=None,
                api_key=None,
            )
            model.predict("test")

        mock_openai_cls.assert_called_once_with(
            api_key="env-test-key",
            base_url="https://api.minimax.io/v1",
        )

    @patch(MOCK_TARGET)
    def test_model_name_passed_to_api(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._make_mock_response()
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.5-highspeed",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "MiniMax-M2.5-highspeed")


class TestMiniMaxModelFactory(unittest.TestCase):
    """Test that LLMModel factory correctly creates MiniMaxModel instances."""

    def test_create_minimax_model_via_factory(self):
        from promptbench.models import LLMModel
        from promptbench.models.models import MiniMaxModel

        model = LLMModel(
            model="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            api_key="test-key",
        )
        self.assertIsInstance(model.model, MiniMaxModel)

    def test_create_minimax_highspeed_via_factory(self):
        from promptbench.models import LLMModel
        from promptbench.models.models import MiniMaxModel

        model = LLMModel(
            model="MiniMax-M2.7-highspeed",
            max_new_tokens=100,
            temperature=0.5,
            api_key="test-key",
        )
        self.assertIsInstance(model.model, MiniMaxModel)

    def test_factory_passes_system_prompt(self):
        from promptbench.models import LLMModel

        model = LLMModel(
            model="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt="Custom prompt",
            api_key="test-key",
        )
        self.assertEqual(model.model.system_prompt, "Custom prompt")

    def test_factory_rejects_unsupported_model(self):
        from promptbench.models import LLMModel

        with self.assertRaises(ValueError):
            LLMModel(model="nonexistent-model", api_key="key")

    @patch(MOCK_TARGET)
    def test_callable_interface(self, mock_openai_cls):
        from promptbench.models import LLMModel

        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "callable test"
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_cls.return_value = mock_client

        model = LLMModel(
            model="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            api_key="test-key",
        )
        result = model("What is AI?")

        self.assertEqual(result, "callable test")

    def test_create_all_minimax_models(self):
        from promptbench.models import LLMModel
        from promptbench.models.models import MiniMaxModel

        for model_name in ["MiniMax-M2.7", "MiniMax-M2.7-highspeed", "MiniMax-M2.5", "MiniMax-M2.5-highspeed"]:
            model = LLMModel(
                model=model_name,
                max_new_tokens=100,
                temperature=0.5,
                api_key="test-key",
            )
            self.assertIsInstance(model.model, MiniMaxModel)


class TestMiniMaxModelEdgeCases(unittest.TestCase):
    """Test edge cases for MiniMaxModel."""

    @patch(MOCK_TARGET)
    def test_custom_system_prompt(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="response"))]
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt="You are a math tutor.",
            api_key="test-key",
        )
        model.predict("What is 2+2?")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        messages = call_kwargs["messages"]
        self.assertEqual(messages[0]["content"], "You are a math tutor.")

    @patch(MOCK_TARGET)
    def test_max_tokens_kwarg_override(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="response"))]
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test", max_new_tokens=500)

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["max_tokens"], 500)

    @patch(MOCK_TARGET)
    def test_temperature_kwarg_override(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="response"))]
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test", temperature=0.8)

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["temperature"], 0.8)

    @patch(MOCK_TARGET)
    def test_complex_thinking_tag_stripping(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        content = "<think>\nStep 1: analyze\nStep 2: reason\n</think>\n\nFinal answer: 42"
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=content))]
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        result = model.predict("test")

        self.assertEqual(result, "Final answer: 42")

    @patch(MOCK_TARGET)
    def test_temperature_boundary_just_above_zero(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="response"))]
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.01,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["temperature"], 0.01)

    @patch(MOCK_TARGET)
    def test_temperature_exactly_one(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="response"))]
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=1.0,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["temperature"], 1.0)

    @patch(MOCK_TARGET)
    def test_negative_temperature_clamped(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="response"))]
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=-1.0,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["temperature"], 0.01)

    @patch(MOCK_TARGET)
    def test_default_system_prompt_used(self, mock_openai_cls):
        from promptbench.models.models import MiniMaxModel

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="response"))]
        )
        mock_openai_cls.return_value = mock_client

        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        messages = call_kwargs["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], "You are a helpful assistant.")


if __name__ == "__main__":
    unittest.main()
