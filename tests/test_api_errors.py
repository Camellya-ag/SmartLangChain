import io
import http.client
import json
import unittest
import urllib.error
from unittest.mock import patch

from smartlangchain import (APIAuthenticationError, APIConnectionError, APIError, APIHTTPError,
                            APIRateLimitError, APIServerError, OpenAICompatibleChatModel,
                            OpenAICompatibleEmbeddings, OpenAICompatibleToolModel, RunnableWithRetry)


def http_error(code):
    body = io.BytesIO(b"secret response body")
    return urllib.error.HTTPError("https://example.test", code, "failure", {}, body), body


class APIErrorTest(unittest.TestCase):
    def setUp(self):
        self.chat = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        self.embedding = OpenAICompatibleEmbeddings("test", "secret", "https://example.test/v1")
        self.tool = OpenAICompatibleToolModel("test", "secret", "https://example.test/v1")

    def test_http_classification_all_adapters(self):
        calls = [lambda: self.chat.invoke("q"), lambda: list(self.chat.stream("q")),
                 lambda: self.embedding.embed_query("q"),
                 lambda: self.tool.complete([{"role": "user", "content": "q"}], [])]
        for invoke in calls:
            for status, expected in [(400, APIHTTPError), (401, APIAuthenticationError),
                                     (403, APIAuthenticationError), (429, APIRateLimitError),
                                     (500, APIServerError), (503, APIServerError)]:
                error, body = http_error(status)
                with self.subTest(status=status, invoke=invoke), patch("urllib.request.urlopen", side_effect=error):
                    with self.assertRaises(expected) as captured:
                        invoke()
                    self.assertEqual(captured.exception.status_code, status)
                    self.assertIsInstance(captured.exception, (APIError, RuntimeError))
                    self.assertNotIn("secret", str(captured.exception))
                    self.assertTrue(body.closed)

    def test_network_and_timeout_classification(self):
        calls = [lambda: self.chat.invoke("q"), lambda: list(self.chat.stream("q")),
                 lambda: self.embedding.embed_query("q"),
                 lambda: self.tool.complete([{"role": "user", "content": "q"}], [])]
        for invoke in calls:
            for error in (TimeoutError(), urllib.error.URLError("offline"),
                          ConnectionResetError("connection reset"), http.client.RemoteDisconnected("closed"),
                          http.client.IncompleteRead(b"partial", 1)):
                with self.subTest(invoke=invoke, error=error), patch("urllib.request.urlopen", side_effect=error):
                    with self.assertRaises(APIConnectionError):
                        invoke()

    def test_retry_rate_limit_but_not_authentication(self):
        success = io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())
        limited, _ = http_error(429)
        operation = RunnableWithRetry(self.chat, retry_exceptions=(APIRateLimitError,), max_attempts=2)
        with patch("urllib.request.urlopen", side_effect=[limited, success]) as send:
            self.assertEqual(operation.invoke("q"), "ok")
            self.assertEqual(send.call_count, 2)
        denied, _ = http_error(401)
        with patch("urllib.request.urlopen", side_effect=denied) as send:
            with self.assertRaises(APIAuthenticationError):
                operation.invoke("q")
            self.assertEqual(send.call_count, 1)

    def test_disconnected_response_retries_before_output_but_not_after(self):
        operation = RunnableWithRetry(self.chat, retry_exceptions=(APIConnectionError,), max_attempts=2)
        success = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        with patch("urllib.request.urlopen", side_effect=[http.client.RemoteDisconnected(), success]) as send:
            self.assertEqual(operation.invoke("q"), "ok")
            self.assertEqual(send.call_count, 2)

        class InterruptedStream(io.BytesIO):
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
                yield b'\n'
                raise ConnectionResetError("connection reset")

        response = InterruptedStream()
        with patch("urllib.request.urlopen", return_value=response) as send:
            chunks = operation.stream("q")
            self.assertEqual(next(chunks), "partial")
            with self.assertRaises(APIConnectionError):
                next(chunks)
            self.assertEqual(send.call_count, 1)
        self.assertTrue(response.closed)


if __name__ == "__main__":
    unittest.main()
