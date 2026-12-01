import io
import json
import unittest
from unittest.mock import patch

from smartlangchain import (ChatPromptTemplate, InMemoryChatHistory, MessagesPlaceholder,
                            ModelResponseError, OpenAICompatibleChatModel, RunnableWithMessageHistory)


def response(message, reason="stop"):
    return io.BytesIO(json.dumps({"choices": [{"message": message, "finish_reason": reason}]}).encode())


class ModelResponseTest(unittest.TestCase):
    def setUp(self):
        self.model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")

    def test_normal_and_legacy_responses(self):
        with patch("urllib.request.urlopen", return_value=response({"role": "assistant", "content": "answer"})):
            self.assertEqual(self.model.invoke("q"), "answer")
        # Some compatible services omit finish_reason and role.
        legacy = io.BytesIO(b'{"choices":[{"message":{"content":"legacy"}}]}')
        with patch("urllib.request.urlopen", return_value=legacy):
            self.assertEqual(self.model.invoke("q"), "legacy")

    def test_incomplete_filtered_or_nontext_are_rejected(self):
        cases = [({"content": "partial"}, "length", "length"),
                 ({"content": "partial"}, "content_filter", "content_filter"),
                 ({"content": "partial"}, "tool_calls", "tool_calls"),
                 ({"content": None}, "tool_calls", "tool_calls"),
                 ({"content": "partial"}, "unknown secret", "unexpected_finish"),
                 ({"role": "user", "content": "wrong"}, "stop", "unexpected_role"),
                 ({"content": "partial", "refusal": "no"}, "stop", "refusal"),
                 ({"content": None, "refusal": "no"}, "stop", "refusal"),
                 ({"content": "partial", "tool_calls": [{}]}, "stop", "tool_calls"),
                 ({"content": None}, "stop", "invalid_response")]
        for message, finish, expected in cases:
            with self.subTest(finish=finish, message=message), patch("urllib.request.urlopen", return_value=response(message, finish)):
                with self.assertRaises(ModelResponseError) as captured:
                    self.model.invoke("q")
                self.assertEqual(captured.exception.reason, expected)
                self.assertNotIn("secret", str(captured.exception))

    def test_invalid_json_and_missing_fields(self):
        for raw in (b'not json', b'{}', b'{"choices":[]}', b'\xff'):
            with self.subTest(raw=raw), patch("urllib.request.urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaises(ModelResponseError) as captured:
                    self.model.invoke("q")
                self.assertEqual(captured.exception.reason, "invalid_response")

    def test_truncated_response_not_written_to_conversation(self):
        prompt = ChatPromptTemplate([MessagesPlaceholder("history"), ("user", "{question}")])
        store = InMemoryChatHistory()
        conversation = RunnableWithMessageHistory(prompt | self.model, store)
        with patch("urllib.request.urlopen", return_value=response({"content": "partial"}, "length")):
            with self.assertRaises(ModelResponseError):
                conversation.invoke({"session_id": "a", "question": "q"})
        self.assertEqual(store.get_messages("a"), [])


if __name__ == "__main__":
    unittest.main()
