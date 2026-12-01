import unittest

from smartlangchain import BM25Retriever, Document, EnsembleRetriever, FakeChatModel, RetrievalQA


class BM25Test(unittest.TestCase):
    def test_ranking_frequency_length_and_rare_terms(self):
        docs = [Document("common rare", {"id": "rare"}),
                Document("common common common filler filler filler filler filler", {"id": "long"}),
                Document("common", {"id": "short"})]
        retriever = BM25Retriever(docs, k=3)
        self.assertEqual([d.metadata["id"] for d in retriever.invoke("rare common")][0], "rare")
        self.assertEqual([d.metadata["id"] for d in retriever.invoke("common")][0], "short")
        no_length_norm = BM25Retriever(docs, k=3, b=0)
        self.assertEqual(no_length_norm.invoke("common")[0].metadata["id"], "long")
        self.assertEqual(retriever.invoke("rare rare"), retriever.invoke("rare"))

    def test_add_snapshots_ties_and_composition(self):
        original = Document("苹果", {"source": "a", "nested": [1]})
        retriever = BM25Retriever([original, Document("苹果", {"source": "b"})], k=2)
        original.metadata["nested"].append(2)
        result = retriever.invoke("苹果")
        self.assertEqual([d.metadata["source"] for d in result], ["a", "b"])
        result[0].metadata["nested"].append(3)
        self.assertEqual(retriever.invoke("苹果")[0].metadata["nested"], [1])
        retriever.add_documents([Document("香蕉", {"source": "c"})])
        self.assertEqual(retriever.invoke("香蕉")[0].metadata["source"], "c")
        with self.assertRaises(TypeError):
            retriever.add_documents([Document("橙子"), Document(1)])
        self.assertEqual(retriever.invoke("橙子"), [])
        fused = EnsembleRetriever([retriever], k=1)
        self.assertEqual(RetrievalQA(fused, FakeChatModel("回答")).invoke("香蕉")["documents"][0].text, "香蕉")

    def test_validation_and_empty_inputs(self):
        for options in ({"k1": 0}, {"k1": float("inf")}, {"k1": True}, {"b": -0.1},
                        {"b": 1.1}, {"b": float("nan")}, {"b": "bad"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                BM25Retriever([], **options)
        retriever = BM25Retriever([Document(""), Document("?!")])
        self.assertEqual(retriever.invoke("nothing"), [])
        self.assertEqual(retriever.invoke(" "), [])
        with self.assertRaises(TypeError):
            retriever.invoke(None)


class AsyncBM25Test(unittest.IsolatedAsyncioTestCase):
    async def test_async_matches_sync(self):
        retriever = BM25Retriever([Document("检索文档"), Document("提示模板")])
        self.assertEqual(await retriever.ainvoke("检索"), retriever.invoke("检索"))


if __name__ == "__main__":
    unittest.main()
