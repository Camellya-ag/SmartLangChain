import asyncio
import io
import json
import threading
import unittest
from unittest.mock import patch

from smartlangchain import (ConversationalRetrievalQA, Document, InMemoryChatHistory, InMemoryRetriever, Message,
                            OpenAICompatibleChatModel, PromptTemplate, RetrievalQA, RunnableWithMessageHistory,
                            StringOutputParser)


def response(parts, complete=True):
    events = [{"choices": [{"delta": {"content": part}, "finish_reason": None}]} for part in parts]
    if complete:
        events.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    data = "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()
    return io.BytesIO(data + (b"data: [DONE]\n\n" if complete else b""))


class AsyncModelStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_retrieval_events_stream_model_and_save_answer(self):
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        store = InMemoryChatHistory()
        qa = RetrievalQA(InMemoryRetriever([Document("retrieval facts")]), model)
        chat = RunnableWithMessageHistory(ConversationalRetrievalQA(qa), store, output_key="answer")
        with patch("urllib.request.urlopen", return_value=response(["one", "two"])):
            events = [event async for event in chat.astream_events({"session_id": "s", "question": "retrieval"})]
        self.assertEqual([event["type"] for event in events], ["query", "sources", "delta", "delta", "end"])
        self.assertEqual([events[2]["text"], events[3]["text"]], ["one", "two"])
        self.assertEqual(store.get_messages("s"), [Message("user", "retrieval"), Message("assistant", "onetwo")])

    async def test_incremental_chain_and_close(self):
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        source = response(["one", "two"])
        chain = PromptTemplate("{question}") | model | StringOutputParser()
        with patch("urllib.request.urlopen", return_value=source) as send:
            stream = chain.astream({"question": "hi"})
            self.assertEqual(await anext(stream), "one")
            self.assertFalse(source.closed)
            await stream.aclose()
        self.assertTrue(source.closed)
        self.assertTrue(json.loads(send.call_args.args[0].data)["stream"])

    async def test_truncated_stream_raises_after_partial_output(self):
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        source = response(["partial"], complete=False)
        with patch("urllib.request.urlopen", return_value=source):
            stream = model.astream("hi")
            self.assertEqual(await anext(stream), "partial")
            with self.assertRaises(ValueError):
                await anext(stream)
        self.assertTrue(source.closed)

    async def test_cancel_blocked_read_does_not_block_loop_and_eventually_closes(self):
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        entered = threading.Event()
        release = threading.Event()
        source = response(["one"])

        def open_response(*args, **kwargs):
            entered.set()
            release.wait(5)
            return source

        with patch("urllib.request.urlopen", side_effect=open_response):
            stream = model.astream("hi")
            task = asyncio.create_task(anext(stream))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 1)
            finally:
                release.set()
            for _ in range(100):
                if source.closed:
                    break
                await asyncio.sleep(0.01)
        self.assertTrue(source.closed)


if __name__ == "__main__":
    unittest.main()
