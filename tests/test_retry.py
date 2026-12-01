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
        with self.assertRaises(TypeError):
            RunnableWithRetry(Stream(), retry_exceptions=(TimeoutError,), jitter=1)

    def test_jitter_uses_current_backoff_and_stream_only_before_output(self):
        attempts = []
        def operation(value):
            attempts.append(value)
            if len(attempts) < 3:
                raise TimeoutError("temporary")
            return "ok"

        retry = RunnableWithRetry(RunnableLambda(operation), retry_exceptions=(TimeoutError,), max_attempts=3,
                                  initial_delay=2, backoff=2, max_delay=5, jitter=True)
        with patch("smartlangchain.retry.random.uniform", side_effect=[0.5, 1.5]) as uniform:
            with patch("smartlangchain.retry.time.sleep") as sleep:
                self.assertEqual(retry.invoke("q"), "ok")
        self.assertEqual([call.args for call in uniform.call_args_list], [(0, 2), (0, 4)])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.5, 1.5])

        class Stream(Runnable):
            def __init__(self):
                self.calls = 0
            def invoke(self, value):
                raise NotImplementedError
            def stream(self, value):
                self.calls += 1
                if self.calls == 1:
                    raise TimeoutError("before output")
                yield "part"
                raise TimeoutError("after output")

        stream = Stream()
        retry = RunnableWithRetry(stream, retry_exceptions=(TimeoutError,), initial_delay=2, jitter=True)
        with patch("smartlangchain.retry.random.uniform", return_value=1) as uniform:
            with patch("smartlangchain.retry.time.sleep"):
                iterator = retry.stream("q")
                self.assertEqual(next(iterator), "part")
                with self.assertRaises(TimeoutError):
                    next(iterator)
        self.assertEqual(stream.calls, 2)
        uniform.assert_called_once_with(0, 2)


class AsyncRetryTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_stream_retries_only_before_output_and_closes(self):
        class Flaky(Runnable):
            def __init__(self):
                self.calls = 0
                self.closed = 0

            def invoke(self, value):
                raise NotImplementedError

            async def astream(self, value):
                self.calls += 1
                try:
                    if self.calls == 1:
                        raise TimeoutError("before output")
                    yield value
                    raise TimeoutError("after output")
                finally:
                    self.closed += 1

        source = Flaky()
        retry = RunnableWithRetry(source, retry_exceptions=(TimeoutError,), initial_delay=1)
        with patch("smartlangchain.retry.asyncio.sleep", new_callable=unittest.mock.AsyncMock) as sleep:
            stream = retry.astream("part")
            self.assertEqual(await anext(stream), "part")
            with self.assertRaisesRegex(TimeoutError, "after output"):
                await anext(stream)
        self.assertEqual((source.calls, source.closed), (2, 2))
        sleep.assert_awaited_once_with(1)

    async def test_async_stream_cancellation_during_backoff(self):
        started = asyncio.Event()

        class Failing(Runnable):
            def invoke(self, value):
                raise NotImplementedError

            async def astream(self, value):
                started.set()
                raise TimeoutError()
                yield value

        retry = RunnableWithRetry(Failing(), retry_exceptions=(Exception,), initial_delay=30)
        task = asyncio.create_task(anext(retry.astream(None)))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_async_jitter(self):
        attempts = []
        async def operation(value):
            attempts.append(value)
            if len(attempts) == 1:
                raise TimeoutError("temporary")
            return "ok"
        retry = RunnableWithRetry(AsyncRunnableLambda(operation), retry_exceptions=(TimeoutError,),
                                  initial_delay=2, jitter=True)
        with patch("smartlangchain.retry.random.uniform", return_value=0.5):
            with patch("smartlangchain.retry.asyncio.sleep", new_callable=unittest.mock.AsyncMock) as sleep:
                self.assertEqual(await retry.ainvoke("q"), "ok")
        sleep.assert_awaited_once_with(0.5)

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
