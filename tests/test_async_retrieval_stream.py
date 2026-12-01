import asyncio
import unittest
from unittest.mock import patch

from smartlangchain import (AsyncRunnableLambda, ConversationalRetrievalQA, Document, InMemoryChatHistory,
                            InMemoryRetriever, Message, RetrievalQA, Runnable, RunnableWithMessageHistory)


class AsyncModel(Runnable):
    def __init__(self):
        self.prompts = []
        self.closed = 0

    def invoke(self, value):
        return "unused"

    async def astream(self, value):
        self.prompts.append(value)
        try:
            yield "答"
            yield "案"
        finally:
            self.closed += 1


class AsyncRetrievalStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_sources_are_isolated_and_empty_retrieval_skips_model(self):
        model = AsyncModel()
        qa = RetrievalQA(InMemoryRetriever([Document("检索资料")]), model)
        events = qa.astream_events("检索")
        sources = await anext(events)
        sources["documents"][0].text = "modified"
        self.assertEqual([event async for event in events],
                         [{"type": "delta", "text": "答"}, {"type": "delta", "text": "案"}, {"type": "end"}])
        self.assertIn("检索资料", model.prompts[0])
        self.assertNotIn("modified", model.prompts[0])
        empty = RetrievalQA(InMemoryRetriever([]), model)
        self.assertEqual([event["type"] async for event in empty.astream_events("query")],
                         ["sources", "delta", "end"])
        self.assertEqual(len(model.prompts), 1)

    async def test_conversation_saves_before_end_and_rewrites(self):
        model = AsyncModel()
        qa = RetrievalQA(InMemoryRetriever([Document("检索资料")]), model)
        rewrites = []

        async def rewrite(value):
            rewrites.append(value)
            return "检索 " + value["question"]

        store = InMemoryChatHistory()
        chat = RunnableWithMessageHistory(ConversationalRetrievalQA(qa, question_rewriter=AsyncRunnableLambda(rewrite)),
                                          store, output_key="answer")
        stream = chat.astream_events({"session_id": "a", "question": "检索"})
        self.assertEqual([await anext(stream) for _ in range(4)],
                         [{"type": "query", "text": "检索"},
                          {"type": "sources", "documents": [Document("检索资料")]},
                          {"type": "delta", "text": "答"}, {"type": "delta", "text": "案"}])
        self.assertEqual(store.get_messages("a"), [])
        self.assertEqual(await anext(stream), {"type": "end"})
        await stream.aclose()
        self.assertEqual(store.get_messages("a"), [Message("user", "检索"), Message("assistant", "答案")])
        next_events = [event async for event in chat.astream_events({"session_id": "a", "question": "更多"})]
        self.assertEqual(next_events[0], {"type": "query", "text": "检索 更多"})
        self.assertEqual(rewrites[0]["history"][-1], Message("assistant", "答案"))

    async def test_close_and_storage_failure_do_not_complete(self):
        model = AsyncModel()
        store = InMemoryChatHistory()
        chat = RunnableWithMessageHistory(ConversationalRetrievalQA(
            RetrievalQA(InMemoryRetriever([Document("检索")]), model)), store, output_key="answer")
        stream = chat.astream_events({"session_id": "a", "question": "检索"})
        for _ in range(3):
            await anext(stream)
        await stream.aclose()
        self.assertEqual(model.closed, 1)
        self.assertEqual(store.get_messages("a"), [])
        stream = chat.astream_events({"session_id": "a", "question": "检索"})
        with patch.object(store, "append_turn", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                _ = [event async for event in stream]
        self.assertEqual(store.get_messages("a"), [])

    async def test_invalid_events_and_cancel_do_not_save(self):
        class Broken(Runnable):
            def invoke(self, value):
                return None

            async def astream_events(self, value):
                yield {"type": "sources", "documents": []}
                yield {"type": "end"}
                yield {"type": "delta", "text": "late"}

        store = InMemoryChatHistory()
        chat = RunnableWithMessageHistory(Broken(), store, output_key="answer")
        with self.assertRaises(ValueError):
            _ = [event async for event in chat.astream_events({"session_id": "a", "question": "q"})]
        self.assertEqual(store.get_messages("a"), [])

        started, closed = asyncio.Event(), asyncio.Event()

        class Waiting(AsyncModel):
            async def astream(self, value):
                try:
                    started.set()
                    await asyncio.Event().wait()
                    yield "answer"
                finally:
                    closed.set()

        chat = RunnableWithMessageHistory(ConversationalRetrievalQA(
            RetrievalQA(InMemoryRetriever([Document("检索")]), Waiting())), store, output_key="answer")
        stream = chat.astream_events({"session_id": "a", "question": "检索"})
        await anext(stream)
        await anext(stream)
        task = asyncio.create_task(anext(stream))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual(store.get_messages("a"), [])


if __name__ == "__main__":
    unittest.main()
