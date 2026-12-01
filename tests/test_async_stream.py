import asyncio
import unittest

from smartlangchain import (AsyncRunnableLambda, JsonOutputParser, Runnable, RunnablePassthrough,
                            StringOutputParser)


class StreamSource(Runnable):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def invoke(self, value):
        return "".join(self.chunks)

    async def astream(self, value):
        try:
            for chunk in self.chunks:
                yield chunk
        finally:
            self.closed = True


class AsyncStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_incremental_chain_and_early_close(self):
        source = StreamSource(["a", "b"])
        stream = (source | RunnablePassthrough() | StringOutputParser()).astream(None)
        self.assertEqual(await anext(stream), "a")
        self.assertFalse(source.closed)
        await stream.aclose()
        self.assertTrue(source.closed)

    async def test_buffering_and_async_fallback(self):
        source = StreamSource(['{"value":', '2}'])

        async def double(value):
            await asyncio.sleep(0)
            return value["value"] * 2

        chain = source | JsonOutputParser() | AsyncRunnableLambda(double)
        self.assertEqual([item async for item in chain.astream(None)], [4])
        self.assertTrue(source.closed)

    async def test_invalid_chunks_and_cancellation_close_source(self):
        source = StreamSource(["valid", 1])
        with self.assertRaises(TypeError):
            _ = [item async for item in (source | StringOutputParser()).astream(None)]
        self.assertTrue(source.closed)

        closed = asyncio.Event()
        waiting = asyncio.Event()

        class WaitingSource(Runnable):
            def invoke(self, value):
                return value

            async def astream(self, value):
                try:
                    waiting.set()
                    await asyncio.Event().wait()
                    yield value
                finally:
                    closed.set()

        stream = (WaitingSource() | RunnablePassthrough()).astream(None)
        task = asyncio.create_task(anext(stream))
        await waiting.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())


if __name__ == "__main__":
    unittest.main()
