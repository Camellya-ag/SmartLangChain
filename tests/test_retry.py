import asyncio
import unittest
from unittest.mock import patch

from smartlangchain import AsyncRunnableLambda, Runnable, RunnableLambda, RunnableWithRetry


class RetryTest(unittest.TestCase):
    def test_sync_retry_and_exponential_delay(self):
        calls = []

        def operation(value):
            calls.append(value)
            if len(calls) < 4:
                raise TimeoutError("temporary")
            return "ok"

        runnable = RunnableWithRetry(RunnableLambda(operation), retry_exceptions=(TimeoutError,), max_attempts=4,
                                     initial_delay=1, backoff=2, max_delay=3)
        with patch("smartlangchain.retry.time.sleep") as sleep:
            self.assertEqual(runnable.invoke("q"), "ok")
        self.assertEqual(calls, ["q"] * 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 3])

    def test_nonretryable_and_exhaustion(self):
        calls = []

        def fail(_):
            calls.append(1)
            raise ValueError("failure")

        with self.assertRaises(ValueError):
            RunnableWithRetry(RunnableLambda(fail), retry_exceptions=(TimeoutError,)).invoke(None)
        self.assertEqual(len(calls), 1)
        with self.assertRaises(ValueError):
            RunnableWithRetry(RunnableLambda(fail), retry_exceptions=(ValueError,), max_attempts=2).invoke(None)
        self.assertEqual(len(calls), 3)

    def test_stream_retry_before_output_but_not_after(self):
        class Flaky(Runnable):
            def __init__(self):
                self.calls, self.closed = 0, 0

            def invoke(self, value):
                raise NotImplementedError

            def stream(self, value):
                self.calls += 1
                try:
                    if self.calls == 1:
                        raise TimeoutError("before first chunk")
                    yield "part"
                    raise TimeoutError("after first chunk")
                finally:
                    self.closed += 1

        flaky = Flaky()
        stream = RunnableWithRetry(flaky, retry_exceptions=(TimeoutError,), max_attempts=4).stream(None)
        self.assertEqual(next(stream), "part")
        with self.assertRaises(TimeoutError):
            next(stream)
        self.assertEqual((flaky.calls, flaky.closed), (2, 2))

    def test_close_stream_and_configuration(self):
        closed = []

        class Stream(Runnable):
            def invoke(self, value):
                return value

            def stream(self, value):
                try:
                    yield value
                    yield value
                finally:
                    closed.append(True)

        iterator = RunnableWithRetry(Stream(), retry_exceptions=(TimeoutError,)).stream("one")
        self.assertEqual(next(iterator), "one")
        iterator.close()
        self.assertEqual(closed, [True])
        for errors in ((), (BaseException,), ("bad",)):
            with self.subTest(errors=errors), self.assertRaises(ValueError):
                RunnableWithRetry(Stream(), retry_exceptions=errors)
        with self.assertRaises(ValueError):
            RunnableWithRetry(Stream(), retry_exceptions=(TimeoutError,), initial_delay=2, max_delay=1)


class AsyncRetryTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_retry_and_cancellation(self):
        calls = []

        async def flaky(value):
            calls.append(value)
            if len(calls) == 1:
                raise TimeoutError("temporary")
            return "ok"

        retry = RunnableWithRetry(AsyncRunnableLambda(flaky), retry_exceptions=(TimeoutError,))
        self.assertEqual(await retry.ainvoke("x"), "ok")
        self.assertEqual(len(calls), 2)
        started = asyncio.Event()

        async def wait(_):
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(RunnableWithRetry(AsyncRunnableLambda(wait), retry_exceptions=(Exception,)).ainvoke(None))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task


if __name__ == "__main__":
    unittest.main()
