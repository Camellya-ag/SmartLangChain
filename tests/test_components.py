import io
import json
import unittest
from unittest.mock import patch

from smartlangchain import (Document, FakeChatModel, InMemoryRetriever, JsonOutputParser,
                            OpenAICompatibleChatModel, PromptTemplate, RunnableLambda,
                            RunnableParallel, TextSplitter)


class ComponentsTest(unittest.TestCase):
    def test_chain_and_batch(self):
        chain = PromptTemplate("Hello {name}") | FakeChatModel(lambda s: s.upper()) | str.lower
        self.assertEqual(chain.batch([{"name": "Ada"}, {"name": "Bob"}]), ["hello ada", "hello bob"])
        with self.assertRaises(KeyError):
            chain.invoke({})

    def test_parallel_and_json(self):
        branch = RunnableParallel({"original": lambda x: x, "length": len})
        self.assertEqual(branch.invoke("abc"), {"original": "abc", "length": 3})
        self.assertEqual((RunnableLambda(lambda _: '{"ok": true}') | JsonOutputParser()).invoke(None), {"ok": True})
        with self.assertRaises(json.JSONDecodeError):
            JsonOutputParser().invoke("bad")

    def test_split_and_retrieve(self):
        chunks = TextSplitter(4, 1).split_documents([Document("abcdef", {"source": "x"})])
        self.assertEqual([(x.text, x.metadata["start"]) for x in chunks], [("abcd", 0), ("def", 3)])
        self.assertEqual(chunks[0].metadata["source"], "x")
        docs = [Document("苹果香蕉"), Document("检索器查找文档")]
        retriever = InMemoryRetriever(docs, k=1)
        self.assertEqual(retriever.invoke("检索文档"), [docs[1]])
        self.assertEqual(retriever.invoke(""), [])
        self.assertEqual(retriever.invoke("unmatched"), [])
        with self.assertRaises(ValueError):
            TextSplitter(4, 4)

    def test_model_request_and_response(self):
        response = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        with patch("urllib.request.urlopen", return_value=response) as send:
            model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1/")
            self.assertEqual(model.invoke("hello"), "ok")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(json.loads(request.data)["messages"][0]["content"], "hello")


if __name__ == "__main__":
    unittest.main()
