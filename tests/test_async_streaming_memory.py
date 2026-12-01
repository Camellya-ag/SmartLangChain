import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smartlangchain import InMemoryChatHistory, Message, Runnable, RunnableWithMessageHistory, SQLiteChatHistory


class Pieces(Runnable):
    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error
        self.inputs = []
        self.closed = 0

    def invoke(self, value):
        raise NotImplementedError

    async def astream(self, value):
        self.inputs.append(value)
        try:
            for chunk in self.chunks:
                yield chunk
            if self.error:
                raise self.error
        finally:
            self.closed += 1


class AsyncStreamingMemoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_completed_turn_and_recent_history_are_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.sqlite"
            store = SQLiteChatHistory(path)
            source = Pieces(["你", "好"])
            chat = RunnableWithMessageHistory(source, store, max_turns=1)
            stream = chat.astream({"session_id": "a", "question": "第一问"})
            self.assertEqual(await anext(stream), "你")
            self.assertEqual(store.get_messages("a"), [])
            self.assertEqual([chunk async for chunk in stream], ["好"])
            self.assertEqual([chunk async for chunk in chat.astream({"session_id": "a", "question": "继续"})],
                             ["你", "好"])
            self.assertEqual(source.inputs[1]["history"],
                             [Message("user", "第一问"), Message("assistant", "你好")])
            self.assertEqual(len(SQLiteChatHistory(path).get_messages("a")), 4)
            self.assertEqual(source.closed, 2)

    async def test_early_close_failure_and_invalid_chunks_do_not_save(self):
        store = InMemoryChatHistory()
        source = Pieces(["part", "rest"])
        stream = RunnableWithMessageHistory(source, store).astream({"session_id": "a", "question": "q"})
        self.assertEqual(await anext(stream), "part")
        await stream.aclose()
        self.assertEqual(source.closed, 1)
        for source in (Pieces(["part"], ValueError("failed")), Pieces(["part", 1])):
            with self.assertRaises((ValueError, TypeError)):
                _ = [chunk async for chunk in
                     RunnableWithMessageHistory(source, store).astream({"session_id": "a", "question": "q"})]
            self.assertEqual(source.closed, 1)
        self.assertEqual(store.get_messages("a"), [])

    async def test_cancellation_and_storage_error(self):
        started, closed = asyncio.Event(), asyncio.Event()

        class Waiting(Runnable):
            def invoke(self, value):
                raise NotImplementedError

            async def astream(self, value):
                try:
                    started.set()
                    await asyncio.Event().wait()
                    yield "answer"
                finally:
                    closed.set()

        store = InMemoryChatHistory()
        chat = RunnableWithMessageHistory(Waiting(), store)
        task = asyncio.create_task(anext(chat.astream({"session_id": "a", "question": "q"})))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual(store.get_messages("a"), [])

        chat = RunnableWithMessageHistory(Pieces(["answer"]), store)
        stream = chat.astream({"session_id": "a", "question": "q"})
        with patch.object(store, "append_turn", side_effect=RuntimeError("storage failed")):
            self.assertEqual(await anext(stream), "answer")
            with self.assertRaisesRegex(RuntimeError, "storage failed"):
                await anext(stream)
        self.assertEqual(store.get_messages("a"), [])

    async def test_structured_output_stream_is_rejected(self):
        chat = RunnableWithMessageHistory(Pieces([]), InMemoryChatHistory(), output_key="answer")
        with self.assertRaises(NotImplementedError):
            _ = [chunk async for chunk in chat.astream({"session_id": "a", "question": "q"})]


if __name__ == "__main__":
    unittest.main()
