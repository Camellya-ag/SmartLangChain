import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smartlangchain import (ChatHistoryStore, InMemoryChatHistory, Message, Runnable,
                            RunnableLambda, RunnableWithMessageHistory, SQLiteChatHistory)


class LegacyHistory(ChatHistoryStore):
    def __init__(self):
        self.inner = InMemoryChatHistory()

    def get_messages(self, session_id):
        return self.inner.get_messages(session_id)

    def append_turn(self, session_id, user, assistant):
        self.inner.append_turn(session_id, user, assistant)

    def clear(self, session_id):
        self.inner.clear(session_id)


class EventRunnable(Runnable):
    def invoke(self, value):
        return {"answer": str(len(value["history"]))}

    def stream_events(self, value):
        yield {"type": "sources", "documents": []}
        yield {"type": "delta", "text": str(len(value["history"]))}
        yield {"type": "end"}


class WindowTest(unittest.IsolatedAsyncioTestCase):
    async def test_stores_preserve_turn_order_and_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            for store in (LegacyHistory(), InMemoryChatHistory(), SQLiteChatHistory(Path(directory) / "chat.db")):
                for number in range(3):
                    store.append_turn("a", Message("user", str(number)), Message("assistant", "answer" + str(number)))
                    store.append_turn("b", Message("user", "other"), Message("assistant", "other"))
                self.assertEqual(store.get_recent_messages("a", 2), store.get_messages("a")[-4:])
                self.assertEqual(store.get_recent_messages("a", 0), [])
                self.assertEqual(store.get_recent_messages("a", 10**30), store.get_messages("a"))
                for bad in (-1, True, 1.5):
                    with self.assertRaises(ValueError):
                        store.get_recent_messages("a", bad)
                chain = RunnableWithMessageHistory(RunnableLambda(lambda data: str(len(data["history"]))),
                                                   store, max_turns=1)
                self.assertEqual(chain.invoke({"session_id": "a", "question": "sync"}), "2")
                self.assertEqual(await chain.ainvoke({"session_id": "a", "question": "async"}), "2")
                self.assertEqual(list(chain.stream({"session_id": "a", "question": "stream"})), ["2"])
                events = RunnableWithMessageHistory(EventRunnable(), store, max_turns=1, output_key="answer")
                self.assertEqual(list(events.stream_events({"session_id": "a", "question": "event"}))[1]["text"], "2")

    async def test_sqlite_uses_bounded_query(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteChatHistory(Path(directory) / "chat.db")
            for number in range(4):
                store.append_turn("a", Message("user", str(number)), Message("assistant", "ok"))
            statements = []
            connect = store._connect

            def traced_connection():
                connection = connect()
                connection.set_trace_callback(statements.append)
                return connection

            with patch.object(store, "_connect", side_effect=traced_connection):
                result = store.get_recent_messages("a", 2)
            self.assertEqual([message.content for message in result], ["2", "ok", "3", "ok"])
            self.assertTrue(any("ORDER BY id DESC LIMIT 2" in statement for statement in statements))
            with patch.object(store, "_connect", side_effect=AssertionError("unexpected read")):
                self.assertEqual(store.get_recent_messages("a", 0), [])


if __name__ == "__main__":
    unittest.main()
