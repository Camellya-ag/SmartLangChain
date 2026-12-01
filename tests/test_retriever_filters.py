import unittest

from smartlangchain import (BM25Retriever, Document, EnsembleRetriever, HashEmbeddings,
                            InMemoryRetriever, InMemoryVectorStore)


class RetrieverFilterTest(unittest.IsolatedAsyncioTestCase):
    async def test_lexical_filter_before_top_k_and_async(self):
        docs = [Document("apple", {"group": "other", "active": True}),
                Document("apple extra", {"group": "wanted", "active": True}),
                Document("apple", {"group": "wanted", "active": 1}),
                Document("apple", {})]
        for cls in (InMemoryRetriever, BM25Retriever):
            where = {"group": "wanted", "active": True}
            retriever = cls(docs, k=1, where=where)
            where["group"] = "other"
            with self.subTest(retriever=cls.__name__):
                result = retriever.invoke("apple")
                self.assertEqual([d.text for d in result], ["apple extra"])
                self.assertEqual(await retriever.ainvoke("apple"), result)
                retriever.add_documents([Document("apple", {"group": "wanted", "active": True})])
                self.assertEqual(retriever.invoke("apple")[0].text, "apple")
                self.assertEqual(cls(docs, where={"group": None}).invoke("apple"), [])

    async def test_bm25_statistics_apply_to_filtered_corpus(self):
        allowed = [Document("apple", {"group": "a"}), Document("pear", {"group": "a"})]
        others = [Document("apple", {"group": "b"}) for _ in range(12)]
        filtered = BM25Retriever(allowed + others, k=2, where={"group": "a"})
        standalone = BM25Retriever(allowed, k=2)
        self.assertEqual(filtered.invoke("apple pear"), standalone.invoke("apple pear"))
        self.assertEqual([doc.text for doc in filtered.invoke("apple pear")], ["apple", "pear"])

    async def test_filtered_hybrid_does_not_return_other_branch_results(self):
        docs = [Document("apple", {"group": "other", "source": "other"}),
                Document("apple banana", {"group": "wanted", "source": "wanted"})]
        where = {"group": "wanted"}
        store = InMemoryVectorStore(HashEmbeddings())
        store.add_documents(docs)
        hybrid = EnsembleRetriever([BM25Retriever(docs, where=where),
                                    store.as_retriever(where=where)], k=4)
        self.assertEqual([d.metadata["source"] for d in hybrid.invoke("apple")], ["wanted"])
        self.assertEqual(await hybrid.ainvoke("apple"), hybrid.invoke("apple"))

    async def test_invalid_filters(self):
        for cls in (InMemoryRetriever, BM25Retriever):
            for where in ("bad", {"": 1}, {"x": []}, {"x": float("nan")}):
                with self.subTest(cls=cls.__name__, where=where), self.assertRaises((TypeError, ValueError)):
                    cls([], where=where)


if __name__ == "__main__":
    unittest.main()
