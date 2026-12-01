import io
import json
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

from smartlangchain import ChatGenerationOptions, OpenAICompatibleChatModel, OpenAICompatibleToolModel


class ModelOptionsTest(unittest.TestCase):
    def test_options_are_consistent_across_requests(self):
        options = ChatGenerationOptions(temperature=0, top_p=0.8, max_completion_tokens=64)
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1", options=options)
        normal = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        stream = io.BytesIO(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        tool = io.BytesIO(b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}]}')
        tool_model = OpenAICompatibleToolModel("test", "secret", "https://example.test/v1", options=options)
        with patch("urllib.request.urlopen", side_effect=[normal, stream, tool]) as send:
            self.assertEqual(model.invoke("q"), "ok")
            self.assertEqual(list(model.stream("q")), [])
            self.assertEqual(tool_model.complete([{"role": "user", "content": "q"}], []).content, "ok")
        for call in send.call_args_list:
            payload = json.loads(call.args[0].data)
            self.assertEqual(payload["temperature"], 0.0)
            self.assertEqual(payload["top_p"], 0.8)
            self.assertEqual(payload["max_completion_tokens"], 64)
            self.assertNotIn("max_tokens", payload)

    def test_defaults_omitted_legacy_limit_and_immutability(self):
        self.assertEqual(ChatGenerationOptions().to_payload(), {})
        options = ChatGenerationOptions(max_tokens=100)
        self.assertEqual(options.to_payload(), {"max_tokens": 100})
        with self.assertRaises(FrozenInstanceError):
            options.max_tokens = 5
        copy = options.to_payload()
        copy["max_tokens"] = 1
        self.assertEqual(options.max_tokens, 100)

    def test_invalid_values_fail_before_any_request(self):
        for kwargs in ({"temperature": -1}, {"temperature": float("nan")}, {"temperature": True},
                       {"top_p": 1.1}, {"max_tokens": False}, {"max_tokens": 0},
                       {"max_completion_tokens": 1, "max_tokens": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ChatGenerationOptions(**kwargs)
        with self.assertRaises(TypeError):
            OpenAICompatibleChatModel("test", "secret", "https://example.test", options={})
        with self.assertRaises(TypeError):
            OpenAICompatibleToolModel("test", "secret", "https://example.test", options={})
        for timeout in (True, float("nan"), float("inf"), 0):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                OpenAICompatibleChatModel("test", "secret", "https://example.test", timeout=timeout)


if __name__ == "__main__":
    unittest.main()
