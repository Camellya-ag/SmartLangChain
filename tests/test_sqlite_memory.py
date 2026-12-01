import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from smartlangchain import Message, RunnableLambda, RunnableWithMessageHistory, SQLiteChatHistory


class SQLiteMemoryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "chat.sqlite3"
        self.store = SQLiteChatHistory(self.path)

    def test_reopen_resume_and_clear_one_session(self):
        chain = RunnableWithMessageHistory(RunnableLambda(lambda data: str(len(data["history"]))), self.store)
        self.assertEqual(chain.invoke({"session_id": "alice", "question": "你好"}), "0")
        chain.invoke({"session_id": "bob", "question": "独立"})
        reopened = SQLiteChatHistory(self.path)
        resumed = RunnableWithMessageHistory(RunnableLambda(lambda data: str(len(data["history"]))), reopened)
        self.assertEqual(resumed.invoke({"session_id": "alice", "question": "继续"}), "2")
        self.assertEqual(self.store.get_messages("alice"), [Message("user", "你好"), Message("assistant", "0"),
                                                            Message("user", "继续"), Message("assistant", "2")])
        reopened.clear("alice")
        self.assertEqual(self.store.get_messages("alice"), [])
        self.assertEqual(len(self.store.get_messages("bob")), 2)

    def test_write_failure_has_no_partial_turn(self):
        self.store.append_turn("a", Message("user", "first"), Message("assistant", "ok"))
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""CREATE TRIGGER fail_insert BEFORE INSERT ON smartlangchain_turns
                                  BEGIN SELECT RAISE(ABORT, 'failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.append_turn("a", Message("user", "second"), Message("assistant", "no"))
        self.assertEqual(self.store.get_messages("a"), [Message("user", "first"), Message("assistant", "ok")])

    def test_concurrent_appends_keep_complete_pairs(self):
        def append(i):
            self.store.append_turn("a", Message("user", str(i)), Message("assistant", str(i)))

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(append, range(20)))
        messages = self.store.get_messages("a")
        self.assertEqual(len(messages), 40)
        self.assertEqual({int(messages[i].content) for i in range(0, 40, 2)}, set(range(20)))
        for i in range(0, 40, 2):
            self.assertEqual((messages[i].role, messages[i + 1].role), ("user", "assistant"))
            self.assertEqual(messages[i].content, messages[i + 1].content)

    def test_invalid_inputs_do_not_write(self):
        for path in ("", ":memory:", "file:test?mode=memory"):
            with self.assertRaises(ValueError):
                SQLiteChatHistory(path)
        with self.assertRaises(ValueError):
            self.store.append_turn("a", Message("assistant", "wrong"), Message("assistant", "x"))
        with self.assertRaises(ValueError):
            self.store.clear(" ")
        self.assertEqual(self.store.get_messages("a"), [])

    def test_invalid_timeout_does_not_create_database(self):
        path = Path(self.temp.name) / "invalid.sqlite"
        for timeout in (0, -1, True, float("nan"), float("inf"), "1", 10**400):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                SQLiteChatHistory(path, timeout=timeout)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
