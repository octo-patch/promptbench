# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Integration tests for MiniMaxModel with the MiniMax API.

These tests require a valid MINIMAX_API_KEY environment variable.
Skip with: pytest tests/test_minimax_integration.py -k "not integration"
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY")
SKIP_REASON = "MINIMAX_API_KEY environment variable not set"


@unittest.skipUnless(MINIMAX_API_KEY, SKIP_REASON)
class TestMiniMaxModelIntegration(unittest.TestCase):
    """Integration tests that call the actual MiniMax API."""

    def test_basic_predict(self):
        from promptbench.models.models import MiniMaxModel

        model = MiniMaxModel(
            model_name="MiniMax-M2.5-highspeed",
            max_new_tokens=50,
            temperature=0.5,
            system_prompt="You are a helpful assistant. Answer briefly.",
            api_key=MINIMAX_API_KEY,
        )
        result = model.predict("What is 2 + 2? Answer with just the number.")
        self.assertIsNotNone(result)
        self.assertIsInstance(result, str)
        self.assertIn("4", result)

    def test_factory_predict(self):
        from promptbench.models import LLMModel

        model = LLMModel(
            model="MiniMax-M2.5-highspeed",
            max_new_tokens=50,
            temperature=0.5,
            system_prompt="Answer with one word.",
            api_key=MINIMAX_API_KEY,
        )
        result = model("What color is the sky on a clear day?")
        self.assertIsNotNone(result)
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)

    def test_multi_turn_conversation(self):
        from promptbench.models.models import MiniMaxModel

        model = MiniMaxModel(
            model_name="MiniMax-M2.5-highspeed",
            max_new_tokens=50,
            temperature=0.5,
            system_prompt="You are a helpful math assistant.",
            api_key=MINIMAX_API_KEY,
        )
        messages = [
            {"role": "user", "content": "What is 3 * 4?"},
            {"role": "assistant", "content": "12"},
            {"role": "user", "content": "Add 5 to that. Answer with just the number."},
        ]
        result = model.predict(messages)
        self.assertIsNotNone(result)
        self.assertIn("17", result)


if __name__ == "__main__":
    unittest.main()
