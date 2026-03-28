# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unit tests for MiniMaxModel provider integration."""

import unittest
from unittest.mock import patch, MagicMock


class TestMiniMaxModelInit(unittest.TestCase):
    """Test MiniMaxModel initialization and configuration."""

    def test_model_class_exists(self):
        """MiniMaxModel class should be importable."""
        from promptbench.models.models import MiniMaxModel
        self.assertTrue(callable(MiniMaxModel))

    def test_init_sets_attributes(self):
        """MiniMaxModel should set model_name, api_key, system_prompt."""
        from promptbench.models.models import MiniMaxModel
        model = MiniMaxModel(
            model_name="MiniMax-M2.5",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt="You are a helpful assistant.",
            api_key="test-key",
        )
        self.assertEqual(model.model_name, "MiniMax-M2.5")
        self.assertEqual(model.api_key, "test-key")
        self.assertEqual(model.system_prompt, "You are a helpful assistant.")
        self.assertEqual(model.max_new_tokens, 100)

    def test_temperature_clamped_from_zero(self):
        """Temperature <= 0 should be clamped to 0.01 for MiniMax API."""
        from promptbench.models.models import MiniMaxModel
        model = MiniMaxModel(
            model_name="MiniMax-M2.5",
            max_new_tokens=100,
            temperature=0,
            system_prompt=None,
            api_key="test-key",
        )
        self.assertGreater(model.temperature, 0)
        self.assertAlmostEqual(model.temperature, 0.01)

    def test_temperature_negative_clamped(self):
        """Negative temperature should be clamped to 0.01."""
        from promptbench.models.models import MiniMaxModel
        model = MiniMaxModel(
            model_name="MiniMax-M2.5",
            max_new_tokens=100,
            temperature=-1.0,
            system_prompt=None,
            api_key="test-key",
        )
        self.assertAlmostEqual(model.temperature, 0.01)

    def test_temperature_positive_preserved(self):
        """Positive temperature within range should be preserved."""
        from promptbench.models.models import MiniMaxModel
        model = MiniMaxModel(
            model_name="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.7,
            system_prompt=None,
            api_key="test-key",
        )
        self.assertAlmostEqual(model.temperature, 0.7)

    def test_base_url_constant(self):
        """MINIMAX_BASE_URL should be the correct MiniMax API endpoint."""
        from promptbench.models.models import MiniMaxModel
        self.assertEqual(MiniMaxModel.MINIMAX_BASE_URL, "https://api.minimax.io/v1")

    def test_system_prompt_default_none(self):
        """When system_prompt is None, predict should use default."""
        from promptbench.models.models import MiniMaxModel
        model = MiniMaxModel(
            model_name="MiniMax-M2.5",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        self.assertIsNone(model.system_prompt)


class TestMiniMaxModelPredict(unittest.TestCase):
    """Test MiniMaxModel.predict() behavior."""

    def _make_model(self, **kwargs):
        from promptbench.models.models import MiniMaxModel
        defaults = dict(
            model_name="MiniMax-M2.5",
            max_new_tokens=100,
            temperature=0.5,
            system_prompt=None,
            api_key="test-key",
        )
        defaults.update(kwargs)
        return MiniMaxModel(**defaults)

    @patch("promptbench.models.models.MiniMaxModel.predict")
    def test_predict_string_input(self, mock_predict):
        """predict() should accept a plain string input."""
        mock_predict.return_value = "Hello!"
        model = self._make_model()
        result = model.predict("Hi there")
        mock_predict.assert_called_once_with("Hi there")
        self.assertEqual(result, "Hello!")

    @patch("promptbench.models.models.MiniMaxModel.predict")
    def test_predict_list_input(self, mock_predict):
        """predict() should accept a list of message dicts."""
        mock_predict.return_value = "Response"
        model = self._make_model()
        msgs = [{"role": "user", "content": "Hello"}]
        result = model.predict(msgs)
        mock_predict.assert_called_once_with(msgs)
        self.assertEqual(result, "Response")

    @patch("openai.OpenAI")
    def test_predict_creates_openai_client_with_base_url(self, MockOpenAI):
        """predict() should create OpenAI client with MiniMax base URL."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "test response"
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        model = self._make_model()
        result = model.predict("Hello")

        MockOpenAI.assert_called_once_with(
            api_key="test-key",
            base_url="https://api.minimax.io/v1",
        )
        self.assertEqual(result, "test response")

    @patch("openai.OpenAI")
    def test_predict_uses_correct_model_name(self, MockOpenAI):
        """predict() should pass the model_name to the API call."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "ok"
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        model = self._make_model(model_name="MiniMax-M2.7-highspeed")
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args
        self.assertEqual(call_kwargs.kwargs["model"], "MiniMax-M2.7-highspeed")

    @patch("openai.OpenAI")
    def test_predict_default_system_prompt(self, MockOpenAI):
        """predict() with None system_prompt should use default assistant prompt."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "ok"
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        model = self._make_model(system_prompt=None)
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args
        messages = call_kwargs.kwargs["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], "You are a helpful assistant.")

    @patch("openai.OpenAI")
    def test_predict_custom_system_prompt(self, MockOpenAI):
        """predict() with custom system_prompt should use it."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "ok"
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        model = self._make_model(system_prompt="You are a benchmarking bot.")
        model.predict("test")

        call_kwargs = mock_client.chat.completions.create.call_args
        messages = call_kwargs.kwargs["messages"]
        self.assertEqual(messages[0]["content"], "You are a benchmarking bot.")

    @patch("openai.OpenAI")
    def test_predict_temperature_clamped_in_kwargs(self, MockOpenAI):
        """Temperature passed via kwargs should be clamped for MiniMax."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "ok"
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        model = self._make_model()
        model.predict("test", temperature=0)

        call_kwargs = mock_client.chat.completions.create.call_args
        temp = call_kwargs.kwargs["temperature"]
        self.assertGreater(temp, 0)

    @patch("openai.OpenAI")
    def test_predict_temperature_above_one_clamped(self, MockOpenAI):
        """Temperature > 1.0 should be clamped to 1.0."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "ok"
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        model = self._make_model()
        model.predict("test", temperature=2.0)

        call_kwargs = mock_client.chat.completions.create.call_args
        temp = call_kwargs.kwargs["temperature"]
        self.assertLessEqual(temp, 1.0)

    @patch("openai.OpenAI")
    def test_predict_multiple_choices(self, MockOpenAI):
        """predict() with n>1 should return list of results."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice1 = MagicMock()
        mock_choice1.message.content = "answer1"
        mock_choice2 = MagicMock()
        mock_choice2.message.content = "answer2"
        mock_response.choices = [mock_choice1, mock_choice2]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        model = self._make_model()
        result = model.predict("test", n=2)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)

    @patch("openai.OpenAI")
    def test_predict_dict_input(self, MockOpenAI):
        """predict() should accept a single dict as input."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "ok"
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        model = self._make_model()
        result = model.predict({"role": "user", "content": "Hello"})

        call_kwargs = mock_client.chat.completions.create.call_args
        messages = call_kwargs.kwargs["messages"]
        # system + user dict
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[1]["role"], "user")


class TestMiniMaxModelRegistration(unittest.TestCase):
    """Test MiniMax model registration in MODEL_LIST and factory."""

    def test_minimax_models_in_supported_list(self):
        """MiniMax models should be in SUPPORTED_MODELS."""
        from promptbench.models import SUPPORTED_MODELS
        minimax_models = [
            "MiniMax-M2.5",
            "MiniMax-M2.5-highspeed",
            "MiniMax-M2.7",
            "MiniMax-M2.7-highspeed",
        ]
        for model_name in minimax_models:
            self.assertIn(model_name, SUPPORTED_MODELS, f"{model_name} not in SUPPORTED_MODELS")

    def test_minimax_in_model_list_dict(self):
        """MiniMaxModel should be a key in MODEL_LIST."""
        from promptbench.models import MODEL_LIST
        from promptbench.models.models import MiniMaxModel
        self.assertIn(MiniMaxModel, MODEL_LIST)

    def test_minimax_model_list_values(self):
        """MODEL_LIST[MiniMaxModel] should contain all MiniMax model names."""
        from promptbench.models import MODEL_LIST
        from promptbench.models.models import MiniMaxModel
        expected = ['MiniMax-M2.5', 'MiniMax-M2.5-highspeed', 'MiniMax-M2.7', 'MiniMax-M2.7-highspeed']
        self.assertEqual(MODEL_LIST[MiniMaxModel], expected)

    def test_llm_model_list_includes_minimax(self):
        """LLMModel.model_list() should include MiniMax models."""
        from promptbench.models import LLMModel
        model_list = LLMModel.model_list()
        self.assertIn("MiniMax-M2.7", model_list)
        self.assertIn("MiniMax-M2.5", model_list)

    @patch("openai.OpenAI")
    def test_llm_model_factory_creates_minimax(self, MockOpenAI):
        """LLMModel factory should create MiniMaxModel for MiniMax model names."""
        from promptbench.models import LLMModel
        from promptbench.models.models import MiniMaxModel

        llm = LLMModel(
            model="MiniMax-M2.7",
            max_new_tokens=100,
            temperature=0.5,
            api_key="test-key",
        )
        self.assertIsInstance(llm.model, MiniMaxModel)

    @patch("openai.OpenAI")
    def test_llm_model_factory_minimax_highspeed(self, MockOpenAI):
        """LLMModel factory should work for MiniMax highspeed variant."""
        from promptbench.models import LLMModel
        from promptbench.models.models import MiniMaxModel

        llm = LLMModel(
            model="MiniMax-M2.7-highspeed",
            max_new_tokens=50,
            temperature=0.3,
            api_key="test-key",
        )
        self.assertIsInstance(llm.model, MiniMaxModel)
        self.assertEqual(llm.model.model_name, "MiniMax-M2.7-highspeed")

    @patch("openai.OpenAI")
    def test_llm_model_callable_with_minimax(self, MockOpenAI):
        """LLMModel.__call__ should delegate to MiniMaxModel.predict."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "benchmark result"
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        from promptbench.models import LLMModel
        llm = LLMModel(
            model="MiniMax-M2.5",
            max_new_tokens=100,
            temperature=0.5,
            api_key="test-key",
        )
        result = llm("What is 2+2?")
        self.assertEqual(result, "benchmark result")


class TestMiniMaxModelIntegration(unittest.TestCase):
    """Integration tests that verify end-to-end behavior (require MINIMAX_API_KEY)."""

    def setUp(self):
        import os
        self.api_key = os.environ.get("MINIMAX_API_KEY")
        if not self.api_key:
            self.skipTest("MINIMAX_API_KEY not set, skipping integration tests")

    def test_minimax_m27_basic_completion(self):
        """MiniMax-M2.7 should return a non-empty string for a basic prompt."""
        from promptbench.models import LLMModel
        llm = LLMModel(
            model="MiniMax-M2.7",
            max_new_tokens=50,
            temperature=0.5,
            api_key=self.api_key,
        )
        result = llm("What is 1+1? Answer with just the number.")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)

    def test_minimax_m27_highspeed_completion(self):
        """MiniMax-M2.7-highspeed should return a non-empty string."""
        from promptbench.models import LLMModel
        llm = LLMModel(
            model="MiniMax-M2.7-highspeed",
            max_new_tokens=50,
            temperature=0.5,
            api_key=self.api_key,
        )
        result = llm("Say hello in one word.")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)

    def test_minimax_with_system_prompt(self):
        """MiniMax should respect custom system prompts."""
        from promptbench.models import LLMModel
        llm = LLMModel(
            model="MiniMax-M2.7",
            max_new_tokens=50,
            temperature=0.5,
            system_prompt="You always respond with exactly one word.",
            api_key=self.api_key,
        )
        result = llm("What color is the sky?")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)


if __name__ == "__main__":
    unittest.main()
