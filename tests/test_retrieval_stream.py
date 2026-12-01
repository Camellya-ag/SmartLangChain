import io
import json
import unittest
from unittest.mock import patch

from smartlangchain import (Document, InMemoryRetriever, OpenAICompatibleChatModel, RetrievalQA,
                            Runnable, RunnableLambda)


def sse(parts, complete=True):
    events = [{"choices": [{"delta": {"content": part}, "finish_reason": None}]} for part in parts]
    if complete:
        events.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    data = "".join("data: " + json.dumps(event, ensure_ascii=False) + "\n\n" for event in events).encode("utf-8")
    return io.BytesIO(data + (b"data: [DONE]\n\n" if complete else b""))


class RetrievalStreamTest(unittest.TestCase):
    def setUp(self):
        self.model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        self.qa = RetrievalQA(InMemoryRetriever([Document("检索文档", {"source": "guide.md"})]), self.model)

    def test_sources_first_then_text_then_end(self):
        response = sse(["答", "案"])
        with patch("urllib.request.urlopen", return_value=response) as send:
            stream = self.qa.stream_events("检索")
            sources = next(stream)
            self.assertEqual(sources["documents"][0].metadata["source"], "guide.md")
            sources["documents"][0].text = "modified"
            self.assertEqual(next(stream), {"type": "delta", "text": "答"})
            self.assertEqual(list(stream), [{"type": "delta", "text": "案"}, {"type": "end"}])
        self.assertTrue(response.closed)
        prompt = json.loads(send.call_args.args[0].data)["messages"][0]["content"]
        self.assertIn("检索文档", prompt)
        self.assertNotIn("modified", prompt)

    def test_empty_retrieval_does_not_call_prompt_or_model(self):
        def forbidden(_):
            raise AssertionError("must not be called")

        qa = RetrievalQA(InMemoryRetriever([]), RunnableLambda(forbidden), prompt=RunnableLambda(forbidden))
        self.assertEqual(list(qa.stream_events("query")), [{"type": "sources", "documents": []},
                                                           {"type": "delta", "text": qa.no_documents_answer},
                                                           {"type": "end"}])

    def test_early_close_and_truncation_close_upstream_without_end(self):
        response = sse(["part", "more"])
        with patch("urllib.request.urlopen", return_value=response):
            stream = self.qa.stream_events("检索")
            self.assertEqual(next(stream)["type"], "sources")
            self.assertEqual(next(stream)["text"], "part")
            stream.close()
        self.assertTrue(response.closed)
        response = sse(["part"], complete=False)
        with patch("urllib.request.urlopen", return_value=response):
            stream = self.qa.stream_events("检索")
            next(stream)
            self.assertEqual(next(stream)["text"], "part")
            with self.assertRaises(ValueError):
                next(stream)
        self.assertTrue(response.closed)

    def test_closing_after_sources_does_not_invoke_model(self):
        with patch("urllib.request.urlopen") as send:
            stream = self.qa.stream_events("检索")
            next(stream)
            stream.close()
            send.assert_not_called()

    def test_nonstreaming_fallback_and_invalid_chunk(self):
        qa = RetrievalQA(InMemoryRetriever([Document("检索")]), RunnableLambda(lambda _: "answer"))
        self.assertEqual([event["type"] for event in qa.stream_events("检索")], ["sources", "delta", "end"])

        class BadModel(Runnable):
            def invoke(self, value):
                return 1

            def stream(self, value):
                yield 1

        stream = RetrievalQA(InMemoryRetriever([Document("检索")]), BadModel()).stream_events("检索")
        next(stream)
        with self.assertRaises(TypeError):
            next(stream)


if __name__ == "__main__":
    unittest.main()
