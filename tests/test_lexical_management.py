import unittest

from smartlangchain import BM25Retriever, Document, EnsembleRetriever, InMemoryRetriever


class LexicalManagementTest(unittest.TestCase):
    def test_batch_replacements_for_both_retrievers(self):
        docs = [Document("old apple", {"source": "a"}), Document("other apple", {"source": "b"}),
                Document("old banana", {"source": "a"}), Document("keep apple", {"source": "c"})]
        for cls in (InMemoryRetriever, BM25Retriever):
            with self.subTest(retriever=cls.__name__):
                retriever = cls(docs, k=10)
                replacements = {"b": [Document("new banana", {"source": "b", "nested": [1]})],
                                "a": [Document("new cherry", {"source": "a"})],
                                "d": [Document("new grape", {"source": "d"})]}
                self.assertEqual(retriever.replace_sources(replacements), {"b": 1, "a": 2, "d": 0})
                replacements["b"][0].metadata["nested"].append(2)
                self.assertEqual([doc.metadata["source"] for doc in retriever.documents], ["a", "b", "c", "d"])
                self.assertEqual(retriever.invoke("old"), [])
                self.assertEqual(retriever.invoke("banana")[0].metadata["nested"], [1])
                self.assertEqual(retriever.replace_sources({}), {})

    def test_batch_failure_leaves_all_sources_unchanged(self):
        for cls in (InMemoryRetriever, BM25Retriever):
            retriever = cls([Document("old apple", {"source": "a"}), Document("old banana", {"source": "b"})])
            before = retriever.documents
            for bad in ({"a": [Document("new", {"source": "a"})], "b": []},
                        {"a": [Document("new", {"source": "a"})], "b": [Document("bad", {"source": "a"})]},
                        {"a": [Document("new", {"source": "a"})], "b": [Document(123, {"source": "b"})]}):
                with self.subTest(retriever=cls.__name__, bad=bad), self.assertRaises((TypeError, ValueError)):
                    retriever.replace_sources(bad)
                self.assertEqual(retriever.documents, before)
                self.assertEqual(retriever.invoke("old"), before)

    def test_replace_delete_and_filter_for_both_retrievers(self):
        for cls in (InMemoryRetriever, BM25Retriever):
            with self.subTest(retriever=cls.__name__):
                docs = [Document("old apple", {"source": "a", "group": "yes"}),
                        Document("other apple", {"source": "b", "group": "yes"}),
                        Document("old banana", {"source": "a", "group": "yes"}),
                        Document("apple", {"source": "c", "group": "no"})]
                retriever = cls(docs, k=10, where={"group": "yes"})
                replacement = [Document("new cherry", {"source": "a", "group": "yes", "nested": [1]})]
                self.assertEqual(retriever.replace_source("a", replacement), 2)
                replacement[0].text = "mutated"
                replacement[0].metadata["nested"].append(2)
                self.assertEqual(retriever.invoke("old"), [])
                self.assertEqual(retriever.invoke("cherry")[0].metadata["nested"], [1])
                self.assertEqual([doc.metadata["source"] for doc in retriever.documents], ["a", "b", "c"])
                self.assertEqual(retriever.replace_source("d", [Document("apple", {"source": "d", "group": "yes"})]), 0)
                self.assertEqual(retriever.delete_sources(["a", "a", "missing"]), 1)
                self.assertEqual(retriever.invoke("cherry"), [])
                fused = EnsembleRetriever([retriever], k=10)
                self.assertEqual({doc.metadata["source"] for doc in fused.invoke("apple")}, {"b", "d"})
                self.assertEqual(retriever.delete_sources(["b", "c", "d"]), 3)
                self.assertEqual(retriever.invoke("apple"), [])

    def test_invalid_replacements_and_deletions_leave_index_unchanged(self):
        for cls in (InMemoryRetriever, BM25Retriever):
            retriever = cls([Document("old", {"source": "a"}), Document("other", {"source": "b"})])
            before = retriever.documents
            bad_batches = [[], [Document("new", {"source": "b"})],
                           [Document("new", {"source": "a"}), Document(123, {"source": "a"})],
                           [Document("new")]]
            for batch in bad_batches:
                with self.subTest(retriever=cls.__name__, batch=batch), self.assertRaises((TypeError, ValueError)):
                    retriever.replace_source("a", batch)
                self.assertEqual(retriever.documents, before)
                self.assertEqual(retriever.invoke("old"), [before[0]])
            for sources in ("a", ["a", ""], [None]):
                with self.assertRaises(ValueError):
                    retriever.delete_sources(sources)
                self.assertEqual(retriever.documents, before)


if __name__ == "__main__":
    unittest.main()
