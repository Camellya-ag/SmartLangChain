import unittest

from smartlangchain import Document, Embeddings, InMemoryVectorStore, RetrievalQA, FakeChatModel


class ExampleEmbeddings(Embeddings):
    def __init__(self):
        self.queries = 0

    def embed_documents(self, texts):
        vectors = {"first": [1, 0], "duplicate": [1, 0], "different": [0.6, 0.8], "outside": [0, 1]}
        return [vectors[text] for text in texts]

    def embed_query(self, text):
        self.queries += 1
        return [1, 0]


class MMRTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = ExampleEmbeddings()
        self.store = InMemoryVectorStore(self.model)
        self.store.add_documents([Document("first", {"group": "a", "nested": [1]}),
                                  Document("duplicate", {"group": "a"}),
                                  Document("different", {"group": "a"}),
                                  Document("outside", {"group": "b"})])

    async def test_diversity_candidate_limit_and_composition(self):
        retriever = self.store.as_mmr_retriever(k=2, fetch_k=3, lambda_mult=0.2, where={"group": "a"})
        result = retriever.invoke("query")
        self.assertEqual([doc.text for doc in result], ["first", "different"])
        self.assertEqual(self.model.queries, 1)
        result[0].metadata["nested"].append(2)
        self.assertEqual((await retriever.ainvoke("query"))[0].metadata["nested"], [1])
        self.assertEqual([doc.text for doc in self.store.as_mmr_retriever(k=2, fetch_k=2, lambda_mult=0).invoke("q")],
                         ["first", "duplicate"])
        self.assertEqual([doc.text for doc in self.store.as_mmr_retriever(k=2, fetch_k=4, lambda_mult=1).invoke("q")],
                         ["first", "duplicate"])
        self.assertEqual(RetrievalQA(retriever, FakeChatModel("answer")).invoke("q")["documents"][1].text,
                         "different")

    async def test_threshold_filter_empty_and_validation(self):
        retriever = self.store.as_mmr_retriever(k=3, min_score=0.9, where={"group": "a"})
        self.assertEqual([doc.text for doc in retriever.invoke("q")], ["first", "duplicate"])
        before = self.model.queries
        self.assertEqual(self.store.as_mmr_retriever(where={"group": "missing"}).invoke("q"), [])
        self.assertEqual(self.model.queries, before)
        for options in ({"k": 0}, {"k": 3, "fetch_k": 2}, {"fetch_k": True},
                        {"lambda_mult": True}, {"lambda_mult": float("nan")}, {"lambda_mult": 1.1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.store.as_mmr_retriever(**options)
        with self.assertRaises(TypeError):
            self.store.max_marginal_relevance_search(None)


if __name__ == "__main__":
    unittest.main()
