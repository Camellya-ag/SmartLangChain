import asyncio
import unittest

from smartlangchain import (AsyncRunnableLambda, PromptTemplate, Runnable, RunnableLambda,
                            RunnableWithFallbacks, StringOutputParser)


class StreamingRunnable(Runnable):
    def __init__(self, outputs, error=None):
        self.outputs, self.error = outputs, error
        self.calls = 0
        self.closed = 0

    def invoke(self, value):
        raise NotImplementedError

    def stream(self, value):
        self.calls += 1
        try:
            yield from self.outputs
            if self.error:
                raise self.error
        finally:
            self.closed += 1


class FallbackTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_stream_fallback_and_close(self):
        class AsyncStream(Runnable):
            def __init__(self, values, error=None):
                self.values, self.error = values, error
                self.calls = self.closed = 0

            def invoke(self, value):
                raise NotImplementedError

            async def astream(self, value):
                self.calls += 1
                try:
                    for item in self.values:
                        yield item
                    if self.error:
                        raise self.error
                finally:
                    self.closed += 1

        failed = AsyncStream([], TimeoutError("failed"))
        backup = AsyncStream(["one", "two"])
        stream = (RunnableWithFallbacks(failed, [backup], exceptions=(TimeoutError,))
                  | StringOutputParser()).astream(None)
        self.assertEqual(await anext(stream), "one")
        await stream.aclose()
        self.assertEqual((failed.closed, backup.closed), (1, 1))

        partial = AsyncStream(["part"], TimeoutError("after output"))
        unused = AsyncStream(["unused"])
        stream = RunnableWithFallbacks(partial, [unused], exceptions=(TimeoutError,)).astream(None)
        self.assertEqual(await anext(stream), "part")
        with self.assertRaisesRegex(TimeoutError, "after output"):
            await anext(stream)
        self.assertEqual((partial.closed, unused.calls), (1, 0))

        empty = AsyncStream([])
        self.assertEqual([item async for item in
                          RunnableWithFallbacks(empty, [unused], exceptions=(TimeoutError,)).astream(None)], [])
        self.assertEqual(unused.calls, 0)

    async def test_order_composition_and_nonmatching_error(self):
        calls = []

        def fail(value):
            calls.append(value)
            raise TimeoutError("unavailable")

        def success(value):
            calls.append(value)
            return "回复 " + value

        fallback = RunnableWithFallbacks(fail, [fail, success], exceptions=(TimeoutError,))
        chain = PromptTemplate("{text}") | fallback | StringOutputParser()
        self.assertEqual(chain.invoke({"text": "问题"}), "回复 问题")
        self.assertEqual(calls, ["问题"] * 3)
        calls.clear()
        self.assertEqual(await chain.ainvoke({"text": "异步"}), "回复 异步")
        self.assertEqual(calls, ["异步"] * 3)
        with self.assertRaises(ValueError):
            RunnableWithFallbacks(lambda _: (_ for _ in ()).throw(ValueError("bad")), [success],
                                  exceptions=(TimeoutError,)).invoke("q")
        with self.assertRaisesRegex(TimeoutError, "last"):
            RunnableWithFallbacks(fail, [lambda _: (_ for _ in ()).throw(TimeoutError("last"))],
                                  exceptions=(TimeoutError,)).invoke("q")

    async def test_stream_falls_back_before_output_and_closes(self):
        first = StreamingRunnable([], TimeoutError("first"))
        second = StreamingRunnable(["one", "two"])
        result = RunnableWithFallbacks(first, [second], exceptions=(TimeoutError,))
        iterator = result.stream("q")
        self.assertEqual(next(iterator), "one")
        iterator.close()
        self.assertEqual((first.closed, second.closed), (1, 1))
        partial = StreamingRunnable(["partial"], TimeoutError("after"))
        unused = StreamingRunnable(["unused"])
        with self.assertRaises(TimeoutError):
            list(RunnableWithFallbacks(partial, [unused], exceptions=(TimeoutError,)).stream("q"))
        self.assertEqual(unused.calls, 0)
        self.assertEqual(list(RunnableWithFallbacks(StreamingRunnable([]), [unused],
                                                    exceptions=(TimeoutError,)).stream("q")), [])
        self.assertEqual(unused.calls, 0)

    async def test_async_cancellation_and_validation(self):
        started = asyncio.Event()
        called = []

        async def wait(value):
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(RunnableWithFallbacks(AsyncRunnableLambda(wait),
                                   [RunnableLambda(lambda value: called.append(value))],
                                   exceptions=(Exception,)).ainvoke("q"))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(called, [])
        for errors in ((), (BaseException,), ("bad",)):
            with self.assertRaises(ValueError):
                RunnableWithFallbacks(lambda value: value, [lambda value: value], exceptions=errors)
        with self.assertRaises(ValueError):
            RunnableWithFallbacks(lambda value: value, [], exceptions=(Exception,))


if __name__ == "__main__":
    unittest.main()
