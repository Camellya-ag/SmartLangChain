import io
import json
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from smartlangchain import OpenAICompatibleChatModel, OpenAICompatibleEmbeddings, OpenAICompatibleToolModel


class HTTPRedirectSecurityTest(unittest.TestCase):
    def assert_not_forwarded(self, request):
        self.assertEqual(request.get_header("Authorization"), "Bearer secret")
        handler = urllib.request.HTTPRedirectHandler()
        for code in (301, 302, 303):
            redirected = handler.redirect_request(request, None, code, "redirect", {}, "https://other.test/path")
            self.assertIsNone(redirected.get_header("Authorization"))
        for code in (307, 308):
            with self.assertRaises(urllib.error.HTTPError) as error:
                handler.redirect_request(request, io.BytesIO(), code, "redirect", {}, "https://other.test/path")
            error.exception.close()

    def test_chat_and_stream_requests(self):
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        response = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        with patch("urllib.request.urlopen", return_value=response) as send:
            self.assertEqual(model.invoke("hello"), "ok")
        self.assert_not_forwarded(send.call_args.args[0])
        stream = io.BytesIO(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        with patch("urllib.request.urlopen", return_value=stream) as send:
            self.assertEqual(list(model.stream("hello")), [])
        self.assert_not_forwarded(send.call_args.args[0])

    def test_embeddings_and_tool_model_requests(self):
        embeddings = OpenAICompatibleEmbeddings("test", "secret", "https://example.test/v1")
        response = io.BytesIO(b'{"data":[{"index":0,"embedding":[1.0]}]}')
        with patch("urllib.request.urlopen", return_value=response) as send:
            self.assertEqual(embeddings.embed_query("hello"), [1.0])
        self.assert_not_forwarded(send.call_args.args[0])
        model = OpenAICompatibleToolModel("test", "secret", "https://example.test/v1")
        data = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())) as send:
            self.assertEqual(model.complete([{"role": "user", "content": "hello"}], []).content, "ok")
        self.assert_not_forwarded(send.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
