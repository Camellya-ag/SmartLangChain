import io
import json
import unittest
from unittest.mock import patch

from smartlangchain import (JsonOutputParser, OpenAICompatibleChatModel, PromptTemplate,
                            Runnable, RunnableLambda, StringOutputParser)


def event(content=None, finish=None):
    return {"choices": [{"index": 0, "delta": {} if content is None else {"content": content},
                         "finish_reason": finish}]}


def stream_bytes(events):
    return io.BytesIO("".join("data: " + json.dumps(item, ensure_ascii=False) + "\r\n\r\n" for item in events).encode("utf-8")
                      + b"data: [DONE]\r\n\r\n")


class Pieces(Runnable):
    def invoke(self, value):
        return '{"name":"小明"}'

    def stream(self, value):
        yield '{"name":'
        yield '"小明"}'


class StreamingTest(unittest.TestCase):
    def setUp(self):
        self.model = OpenAICompatibleChatModel("model", "secret", "https://example.test/v1")

    def test_model_and_chain_yield_incrementally(self):
        response = stream_bytes([event("你好"), event("世界"), event(finish="stop")])
        chain = PromptTemplate("回答：{question}") | self.model | StringOutputParser()
        with patch("urllib.request.urlopen", return_value=response) as send:
            generator = chain.stream({"question": "问候"})
            self.assertEqual(next(generator), "你好")
            self.assertFalse(response.closed)
            self.assertEqual(list(generator), ["世界"])
        self.assertTrue(response.closed)
        payload = json.loads(send.call_args.args[0].data)
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["messages"][0]["content"], "回答：问候")

    def test_close_cascades_to_response(self):
        response = stream_bytes([event("one"), event("two"), event(finish="stop")])
        with patch("urllib.request.urlopen", return_value=response):
            iterator = (PromptTemplate("{x}") | self.model | StringOutputParser()).stream({"x": "hello"})
            self.assertEqual(next(iterator), "one")
            iterator.close()
            self.assertTrue(response.closed)

    def test_buffering_transform_and_none_values(self):
        self.assertEqual(list((Pieces() | JsonOutputParser()).stream(None)), [{"name": "小明"}])
        self.assertEqual(list((RunnableLambda(lambda _: None) | RunnableLambda(lambda x: str(x))).stream(1)), ["None"])

    def test_malformed_truncated_and_non_text_streams_fail(self):
        bad_responses = [b'data: {bad}\n\n', b'data: [DONE]\n\n',
                         b'data: ' + json.dumps(event("partial")).encode() + b'\n\n',
                         stream_bytes([event("partial"), event(finish="length")]).getvalue(),
                         b'data: {"choices":[{"delta":{"tool_calls":[{}]},"finish_reason":null}]}\n\n']
        for raw in bad_responses:
            with self.subTest(raw=raw), patch("urllib.request.urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaises(ValueError):
                    list(self.model.stream("hello"))

    def test_sse_comments_multiline_and_usage(self):
        raw = (b'\xef\xbb\xbf: comment\r\n'
               b'data: {"choices":\r\n'
               b'data: [{"delta":{"content":"ok"},"finish_reason":null}]}\r\n\r\n'
               b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\r\n\r\n'
               b'data: {"choices": []}\r\n\r\n'
               b'data: [DONE]\r\n\r\n')
        with patch("urllib.request.urlopen", return_value=io.BytesIO(raw)):
            self.assertEqual(list(self.model.stream("hello")), ["ok"])


if __name__ == "__main__":
    unittest.main()
