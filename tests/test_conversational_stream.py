import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smartlangchain import (ConversationalRetrievalQA, Document, InMemoryChatHistory, InMemoryRetriever,
                            Message, RetrievalQA, Runnable, RunnableLambda, RunnableWithMessageHistory,
                            SQLiteChatHistory)


class DemoModel(Runnable):
    def __init__(self):
        self.closed = 0

    def invoke(self, prompt):
        return "答案"

    def stream(self, prompt):
        try:
            yield "答"
            yield "案"
        finally:
            self.closed += 1


class ConversationalStreamTest(unittest.TestCase):
    def setUp(self):
        self.model = DemoModel()
        retriever = InMemoryRetriever([Document("检索器查找文档", {"source": "guide.md"})])
        qa = RetrievalQA(retriever, self.model)
        self.rewrites = []

        def rewrite(value):
            self.rewrites.append(value)
            return "检索器 " + value["question"]

        self.chain = ConversationalRetrievalQA(qa, question_rewriter=RunnableLambda(rewrite))
        self.store = InMemoryChatHistory()
        self.chat = RunnableWithMessageHistory(self.chain, self.store, output_key="answer")

    def test_complete_stream_stores_before_end_and_rewrites_followup(self):
        stream = self.chat.stream_events({"session_id": "a", "question": "检索器是什么"})
        self.assertEqual(next(stream), {"type": "query", "text": "检索器是什么"})
        self.assertEqual(next(stream)["documents"][0].metadata["source"], "guide.md")
        self.assertEqual(next(stream), {"type": "delta", "text": "答"})
        self.assertEqual(next(stream), {"type": "delta", "text": "案"})
        self.assertEqual(self.store.get_messages("a"), [])
        self.assertEqual(next(stream), {"type": "end"})
        self.assertEqual(self.store.get_messages("a"), [Message("user", "检索器是什么"), Message("assistant", "答案")])
        self.assertEqual(list(stream), [])
        events = list(self.chat.stream_events({"session_id": "a", "question": "有什么作用"}))
        self.assertEqual(events[0], {"type": "query", "text": "检索器 有什么作用"})
        self.assertEqual(self.rewrites[0]["history"][1], Message("assistant", "答案"))
        self.assertEqual(len(self.store.get_messages("a")), 4)
        list(self.chat.stream_events({"session_id": "b", "question": "检索器是什么"}))
        self.assertEqual(len(self.rewrites), 1)

    def test_close_does_not_save_and_closes_model(self):
        events = self.chat.stream_events({"session_id": "a", "question": "检索器"})
        self.assertEqual(next(events)["type"], "query")
        self.assertEqual(next(events)["type"], "sources")
        self.assertEqual(next(events)["text"], "答")
        events.close()
        self.assertEqual(self.model.closed, 1)
        self.assertEqual(self.store.get_messages("a"), [])

    def test_storage_failure_does_not_emit_end(self):
        stream = self.chat.stream_events({"session_id": "a", "question": "检索器"})
        with patch.object(self.store, "append_turn", side_effect=RuntimeError("failed")):
            self.assertEqual([next(stream)["type"] for _ in range(4)], ["query", "sources", "delta", "delta"])
            with self.assertRaisesRegex(RuntimeError, "failed"):
                next(stream)
        self.assertEqual(self.store.get_messages("a"), [])

    def test_sqlite_history_and_empty_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat.sqlite3"
            chat = RunnableWithMessageHistory(self.chain, SQLiteChatHistory(path), output_key="answer")
            events = list(chat.stream_events({"session_id": "a", "question": "unmatched"}))
            self.assertEqual(events[-1], {"type": "end"})
            self.assertEqual(events[1], {"type": "sources", "documents": []})
            history = SQLiteChatHistory(path).get_messages("a")
            self.assertEqual(history[-1].content, self.chain.qa.no_documents_answer)

    def test_malformed_event_sequences_are_not_saved(self):
        class Broken(Runnable):
            def __init__(self, sequence):
                self.sequence = sequence

            def invoke(self, value):
                return {"answer": "unused"}

            def stream_events(self, value):
                yield from self.sequence

        sequences = [
            [{"type": "delta", "text": "too early"}],
            [{"type": "sources", "documents": []}],
            [{"type": "sources", "documents": []}, {"type": "end"}, {"type": "delta", "text": "late"}],
            [{"type": "sources", "documents": []}, {"type": "delta", "text": 1}, {"type": "end"}],
        ]
        for sequence in sequences:
            chat = RunnableWithMessageHistory(Broken(sequence), self.store, output_key="answer")
            with self.subTest(sequence=sequence), self.assertRaises(ValueError):
                list(chat.stream_events({"session_id": "a", "question": "x"}))
            self.assertEqual(self.store.get_messages("a"), [])


if __name__ == "__main__":
    unittest.main()
