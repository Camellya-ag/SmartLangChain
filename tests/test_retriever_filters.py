import unittest

from smartlangchain import (BM25Retriever, Document, EnsembleRetriever, HashEmbeddings,
                            InMemoryRetriever, InMemoryVectorStore)


class RetrieverFilterTest(unittest.IsolatedAsyncioTestCase):
    async def test_operators_are_consistent_and_snapshot_inputs(self):
        docs = [Document("apple first", {"group": "a", "score": 2, "active": True}),
                Document("apple second", {"group": "b", "score": 2.5, "active": True}),
                Document("apple third", {"group": "a", "score": 3, "active": False}),
                Document("apple fourth", {"group": "a", "score": True, "active": True}),
                Document("apple fifth", {"group": "a", "active": True})]
        where = {"group": {"$in": ["a", "b"]}, "score": {"$gte": 2, "$lt": 3},
                 "active": {"$ne": False}}
        store = InMemoryVectorStore(HashEmbeddings())
        store.add_documents(docs)
        retrievers = [InMemoryRetriever(docs, k=10, where=where), BM25Retriever(docs, k=10, where=where),
                      store.as_retriever(k=10, where=where),
                      store.as_mmr_retriever(k=10, fetch_k=10, where=where)]
        where["group"]["$in"].clear()
        where["score"]["$lt"] = 0
        for retriever in retrievers:
            with self.subTest(retriever=type(retriever).__name__):
                result = retriever.invoke("apple")
                self.assertEqual({doc.text for doc in result}, {"apple first", "apple second"})
                self.assertEqual(await retriever.ainvoke("apple"), result)

    def test_exact_types_missing_and_range_boundaries(self):
        docs = [Document("apple", {"v": True}), Document("apple", {"v": 1}),
                Document("apple", {"v": 1.0}), Document("apple", {"v": None}), Document("apple", {})]
        def metadata(where):
            return [doc.metadata for doc in InMemoryRetriever(docs, k=10, where=where).invoke("apple")]
        self.assertEqual(metadata({"v": {"$in": [True, None]}}), [{"v": True}, {"v": None}])
        self.assertEqual(metadata({"v": {"$ne": 1}}), [{"v": True}, {"v": 1.0}, {"v": None}])
        self.assertEqual(metadata({"v": {"$gt": 0, "$lte": 1}}), [{"v": 1}, {"v": 1.0}])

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
            for where in ("bad", {"": 1}, {"x": []}, {"x": float("nan")}, {"x": {}},
                          {"x": {"$unknown": 1}}, {"x": {"$in": []}}, {"x": {"$in": [float("inf")]}},
                          {"x": {"$gt": True}}, {"x": {"$gte": "1"}}):
                with self.subTest(cls=cls.__name__, where=where), self.assertRaises((TypeError, ValueError)):
                    cls([], where=where)


if __name__ == "__main__":
    unittest.main()
