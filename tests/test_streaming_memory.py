import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smartlangchain import (ChatPromptTemplate, InMemoryChatHistory, Message, MessagesPlaceholder,
                            OpenAICompatibleChatModel, Runnable, RunnableWithMessageHistory, SQLiteChatHistory)


def sse(content, *, done=True):
    events = [{"choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]} for chunk in content]
    if done:
        events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    raw = "".join("data: " + json.dumps(event, ensure_ascii=False) + "\n\n" for event in events).encode("utf-8")
    return io.BytesIO(raw + (b"data: [DONE]\n\n" if done else b""))


class StreamingMemoryTest(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryChatHistory()
        prompt = ChatPromptTemplate([MessagesPlaceholder("history"), ("user", "{question}")])
        model = OpenAICompatibleChatModel("model", "secret", "https://example.test/v1")
        self.chain = RunnableWithMessageHistory(prompt | model, self.store)

    def test_full_stream_saves_and_next_call_includes_history(self):
        responses = [sse(["你", "好"]), sse(["继续"])]
        with patch("urllib.request.urlopen", side_effect=responses) as send:
            iterator = self.chain.stream({"session_id": "a", "question": "问候"})
            self.assertEqual(next(iterator), "你")
            self.assertEqual(self.store.get_messages("a"), [])
            self.assertEqual(list(iterator), ["好"])
            self.assertEqual(list(self.chain.stream({"session_id": "a", "question": "下一问"})), ["继续"])
        payload = json.loads(send.call_args_list[1].args[0].data)
        self.assertEqual(payload["messages"], [{"role": "user", "content": "问候"},
                                                {"role": "assistant", "content": "你好"},
                                                {"role": "user", "content": "下一问"}])
        self.assertEqual(len(self.store.get_messages("a")), 4)

    def test_close_or_truncated_stream_saves_nothing_and_closes_response(self):
        response = sse(["partial", "rest"])
        with patch("urllib.request.urlopen", return_value=response):
            iterator = self.chain.stream({"session_id": "a", "question": "x"})
            self.assertEqual(next(iterator), "partial")
            iterator.close()
        self.assertTrue(response.closed)
        self.assertEqual(self.store.get_messages("a"), [])
        response = sse(["partial"], done=False)
        with patch("urllib.request.urlopen", return_value=response):
            with self.assertRaises(ValueError):
                list(self.chain.stream({"session_id": "a", "question": "x"}))
        self.assertTrue(response.closed)
        self.assertEqual(self.store.get_messages("a"), [])

    def test_sqlite_persistence_and_invalid_chunk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat.sqlite3"
            memory = SQLiteChatHistory(path)
            chain = RunnableWithMessageHistory(self.chain.runnable, memory)
            with patch("urllib.request.urlopen", return_value=sse(["持久", "回答"])):
                self.assertEqual(list(chain.stream({"session_id": "a", "question": "你好"})), ["持久", "回答"])
            self.assertEqual(SQLiteChatHistory(path).get_messages("a"),
                             [Message("user", "你好"), Message("assistant", "持久回答")])

        class Invalid(Runnable):
            def invoke(self, value):
                return 42

            def stream(self, value):
                yield "ok"
                yield 42

        chain = RunnableWithMessageHistory(Invalid(), self.store)
        with self.assertRaises(TypeError):
            list(chain.stream({"session_id": "a", "question": "bad"}))
        self.assertEqual(self.store.get_messages("a"), [])

    def test_nonstreaming_fallback_and_empty_output(self):
        class Empty(Runnable):
            def invoke(self, value):
                return ""

        chain = RunnableWithMessageHistory(Empty(), self.store)
        self.assertEqual(list(chain.stream({"session_id": "a", "question": "x"})), [""])
        self.assertEqual(self.store.get_messages("a"), [Message("user", "x"), Message("assistant", "")])

    def test_storage_failure_raises_after_last_chunk(self):
        iterator = self.chain.stream({"session_id": "a", "question": "x"})
        with patch("urllib.request.urlopen", return_value=sse(["answer"])):
            with patch.object(self.store, "append_turn", side_effect=RuntimeError("storage failed")):
                self.assertEqual(next(iterator), "answer")
                with self.assertRaisesRegex(RuntimeError, "storage failed"):
                    next(iterator)
        self.assertEqual(self.store.get_messages("a"), [])


if __name__ == "__main__":
    unittest.main()
