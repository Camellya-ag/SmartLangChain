import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import io
import unittest
import urllib.error
from unittest.mock import AsyncMock, patch

from smartlangchain import (APIRateLimitError, APIServerError, AsyncRunnableLambda, OpenAICompatibleChatModel,
                            Runnable, RunnableLambda, RunnableWithRetry)


def error_with_header(value, status=429):
    return urllib.error.HTTPError("https://example.test", status, "error", {"Retry-After": value}, io.BytesIO(b"error"))


class RetryAfterTest(unittest.TestCase):
    def test_header_parsing_via_model_adapter(self):
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        values = [("12", 12.0), ("00000000000000000001", 1.0), ("invalid", None),
                  ("-2", None), ("9" * 30, float("inf"))]
        for header, expected in values:
            with self.subTest(header=header), patch("urllib.request.urlopen", side_effect=error_with_header(header)):
                with self.assertRaises(APIRateLimitError) as captured:
                    model.invoke("q")
                self.assertEqual(captured.exception.retry_after, expected)
        future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120), usegmt=True)
        with patch("urllib.request.urlopen", side_effect=error_with_header(future, status=503)):
            with self.assertRaises(APIServerError) as captured:
                model.invoke("q")
            self.assertGreater(captured.exception.retry_after, 110)
            self.assertLessEqual(captured.exception.retry_after, 120)
        past = format_datetime(datetime.now(timezone.utc) - timedelta(seconds=10), usegmt=True)
        with patch("urllib.request.urlopen", side_effect=error_with_header(past)):
            with self.assertRaises(APIRateLimitError) as captured:
                model.invoke("q")
            self.assertEqual(captured.exception.retry_after, 0)

    def test_respects_header_and_caps_without_early_retry(self):
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        retry = RunnableWithRetry(model, retry_exceptions=(APIRateLimitError,), max_attempts=2,
                                  initial_delay=1, max_delay=5, respect_retry_after=True)
        success = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        with patch("urllib.request.urlopen", side_effect=[error_with_header("3"), success]) as send:
            with patch("smartlangchain.retry.time.sleep") as sleep:
                self.assertEqual(retry.invoke("q"), "ok")
        sleep.assert_called_once_with(3.0)
        self.assertEqual(send.call_count, 2)
        with patch("urllib.request.urlopen", side_effect=error_with_header("6")) as send:
            with patch("smartlangchain.retry.time.sleep") as sleep:
                with self.assertRaises(APIRateLimitError):
                    retry.invoke("q")
        self.assertEqual(send.call_count, 1)
        sleep.assert_not_called()

    def test_jitter_never_violates_retry_after(self):
        attempts = []
        def operation(value):
            attempts.append(value)
            if len(attempts) == 1:
                raise APIRateLimitError(429, "Model", retry_after=3)
            return "ok"
        retry = RunnableWithRetry(RunnableLambda(operation), retry_exceptions=(APIRateLimitError,),
                                  initial_delay=4, max_delay=5, jitter=True, respect_retry_after=True)
        with patch("smartlangchain.retry.random.uniform", return_value=1) as uniform:
            with patch("smartlangchain.retry.time.sleep") as sleep:
                self.assertEqual(retry.invoke("q"), "ok")
        uniform.assert_called_once_with(0, 4)
        sleep.assert_called_once_with(3)
        too_long = RunnableWithRetry(RunnableLambda(lambda _: (_ for _ in ()).throw(
            APIRateLimitError(429, "Model", retry_after=6))), retry_exceptions=(APIRateLimitError,),
            initial_delay=4, max_delay=5, jitter=True, respect_retry_after=True)
        with patch("smartlangchain.retry.random.uniform") as uniform:
            with self.assertRaises(APIRateLimitError):
                too_long.invoke("q")
        uniform.assert_not_called()

    def test_default_ignores_header_and_partial_stream_never_retries(self):
        attempts = []

        def operation(_):
            attempts.append(1)
            if len(attempts) == 1:
                raise APIRateLimitError(429, "Model", retry_after=100)
            return "ok"

        retry = RunnableWithRetry(RunnableLambda(operation), retry_exceptions=(APIRateLimitError,), max_attempts=2)
        self.assertEqual(retry.invoke(None), "ok")

        class Partial(Runnable):
            def __init__(self):
                self.calls = 0

            def invoke(self, value):
                return "unused"

            def stream(self, value):
                self.calls += 1
                yield "partial"
                raise APIRateLimitError(429, "Model", retry_after=1)

        stream_model = Partial()
        stream = RunnableWithRetry(stream_model, retry_exceptions=(APIRateLimitError,),
                                   respect_retry_after=True).stream(None)
        self.assertEqual(next(stream), "partial")
        with self.assertRaises(APIRateLimitError):
            next(stream)
        self.assertEqual(stream_model.calls, 1)


class AsyncRetryAfterTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_respects_header(self):
        attempts = []

        async def operation(value):
            attempts.append(value)
            if len(attempts) == 1:
                raise APIRateLimitError(429, "Model", retry_after=3)
            return "ok"

        retry = RunnableWithRetry(AsyncRunnableLambda(operation), retry_exceptions=(APIRateLimitError,),
                                  respect_retry_after=True, max_delay=5)
        with patch("smartlangchain.retry.asyncio.sleep", new_callable=AsyncMock) as sleep:
            self.assertEqual(await retry.ainvoke("q"), "ok")
        sleep.assert_awaited_once_with(3.0)


if __name__ == "__main__":
    unittest.main()
