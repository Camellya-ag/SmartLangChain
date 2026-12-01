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

    def test_stream_response_error_reasons_and_closed_transport(self):
        cases = [({"delta": {}, "finish_reason": "length"}, "length"),
                 ({"delta": {}, "finish_reason": "content_filter"}, "content_filter"),
                 ({"delta": {"tool_calls": [{}]}, "finish_reason": None}, "tool_calls"),
                 ({"delta": {"refusal": "secret"}, "finish_reason": None}, "refusal"),
                 ({"delta": {"role": "user"}, "finish_reason": None}, "unexpected_role"),
                 ({"delta": {}, "finish_reason": "private unknown"}, "unexpected_finish")]
        for choice, expected in cases:
            raw = b'data: ' + json.dumps({"choices": [choice]}).encode() + b'\n\ndata: [DONE]\n\n'
            response_stream = io.BytesIO(raw)
            with self.subTest(expected=expected), patch("urllib.request.urlopen", return_value=response_stream):
                with self.assertRaises(ModelResponseError) as captured:
                    list(self.model.stream("question"))
                self.assertEqual(captured.exception.reason, expected)
                self.assertNotIn("secret", str(captured.exception))
                self.assertNotIn("private", str(captured.exception))
                self.assertTrue(response_stream.closed)
        for raw, expected in ((b'data: {invalid}\n\n', "invalid_response"),
                              (b'\xff\n', "invalid_response"),
                              (b'data: [DONE]\n\n', "incomplete_stream"),
                              (b'data: {"choices": []}\n\n', "incomplete_stream")):
            with self.subTest(raw=raw), patch("urllib.request.urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaises(ModelResponseError) as captured:
                    list(self.model.stream("question"))
                self.assertEqual(captured.exception.reason, expected)

    def test_truncated_stream_does_not_save_partial_conversation(self):
        prompt = ChatPromptTemplate([MessagesPlaceholder("history"), ("user", "{question}")])
        store = InMemoryChatHistory()
        conversation = RunnableWithMessageHistory(prompt | self.model, store)
        partial = {"choices": [{"delta": {"content": "partial"}, "finish_reason": None}]}
        truncated = {"choices": [{"delta": {}, "finish_reason": "length"}]}
        raw = b''.join(b'data: ' + json.dumps(event).encode() + b'\n\n' for event in (partial, truncated))
        with patch("urllib.request.urlopen", return_value=io.BytesIO(raw)):
            stream = conversation.stream({"session_id": "a", "question": "q"})
            self.assertEqual(next(stream), "partial")
            with self.assertRaises(ModelResponseError) as captured:
                next(stream)
        self.assertEqual(captured.exception.reason, "length")
        self.assertEqual(store.get_messages("a"), [])


if __name__ == "__main__":
    unittest.main()
