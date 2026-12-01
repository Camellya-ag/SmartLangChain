import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smartlangchain import Document, Embeddings, InMemoryVectorStore


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1, 0] if text == "first" else [0.9, 0.1] for text in texts]

    def embed_query(self, text):
        return [1, 0]


class VectorManagementTest(unittest.TestCase):
    def setUp(self):
        self.embedding = FixedEmbeddings()
        self.store = InMemoryVectorStore(self.embedding)
        self.store.add_documents([
            Document("first", {"source": "one", "group": "a", "active": True, "version": 1}),
            Document("second", {"source": "two", "group": "b", "active": False, "version": 1}),
            Document("second", {"source": "two", "group": "a", "active": False, "version": True}),
            Document("second", {"source": "three", "group": None}),
        ])

    def test_filter_before_ranking_and_type_exact_equality(self):
        result = self.store.similarity_search_with_score("q", k=1, where={"group": "b"})
        self.assertEqual(result[0][0].metadata["source"], "two")
        docs = self.store.as_retriever(k=10, where={"group": "a", "active": False}).invoke("q")
        self.assertEqual(len(docs), 1)
        self.assertIs(docs[0].metadata["version"], True)
        versions = self.store.as_retriever(k=10, where={"version": 1}).invoke("q")
        self.assertEqual(len(versions), 2)  # bool True must not match integer 1.
        self.assertEqual(len(self.store.as_retriever(where={"group": None}).invoke("q")), 1)

    def test_filter_snapshot_and_empty_candidates_skip_embedding(self):
        conditions = {"group": "a"}
        retriever = self.store.as_retriever(k=10, where=conditions)
        conditions["group"] = "b"
        self.assertEqual(len(retriever.invoke("q")), 2)
        with patch.object(self.embedding, "embed_query", side_effect=AssertionError("unexpected")):
            self.assertEqual(self.store.as_retriever(where={"group": "missing"}).invoke("q"), [])

    def test_delete_sources_and_save(self):
        self.assertEqual(self.store.delete_sources(["two", "two"]), 2)
        self.assertEqual(self.store.delete_sources(["not-present"]), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            self.store.save_local(path, embedding_id="fixed")
            restored = InMemoryVectorStore.load_local(path, self.embedding, embedding_id="fixed")
            self.assertEqual({doc.metadata["source"] for doc in restored.as_retriever(k=10).invoke("q")}, {"one", "three"})
            self.assertEqual(restored.delete_sources(["one", "three"]), 2)
            restored.save_local(path, embedding_id="fixed")
            self.assertEqual(InMemoryVectorStore.load_local(path, self.embedding, embedding_id="fixed")
                             .as_retriever().invoke("q"), [])

    def test_invalid_inputs_do_not_modify_index(self):
        for value in ({"group": []}, {"": "a"}, {"x": float("nan")}):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                self.store.as_retriever(where=value)
        for value in ("one", ["one", ""], [None]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.store.delete_sources(value)
        self.assertEqual(len(self.store.as_retriever(k=10).invoke("q")), 4)

    def test_replace_source_preserves_other_documents_and_persistence(self):
        new = [Document("new chunk", {"source": "two", "group": "new", "start": 0})]
        self.assertEqual(self.store.replace_source("two", new), 2)
        new[0].metadata["group"] = "modified"
        result = self.store.as_retriever(k=10).invoke("q")
        self.assertEqual([doc.metadata["source"] for doc in result], ["one", "two", "three"])
        self.assertEqual(result[1].metadata["group"], "new")
        self.assertEqual(self.store.replace_source("new", [Document("another", {"source": "new"})]), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            self.store.save_local(path, embedding_id="fixed")
            restored = InMemoryVectorStore.load_local(path, self.embedding, embedding_id="fixed")
            self.assertEqual([doc.text for doc in restored.as_retriever(k=10, where={"source": "two"}).invoke("q")],
                             ["new chunk"])

    def test_failed_replace_never_removes_old_chunks(self):
        before = self.store.as_retriever(k=10).invoke("q")
        with patch.object(self.embedding, "embed_documents", side_effect=RuntimeError("provider failed")):
            with self.assertRaisesRegex(RuntimeError, "provider failed"):
                self.store.replace_source("two", [Document("new", {"source": "two"})])
        with patch.object(self.embedding, "embed_documents", return_value=[[1, 0], [0, 0]]):
            with self.assertRaises(ValueError):
                self.store.replace_source("two", [Document("new", {"source": "two"}),
                                                   Document("new2", {"source": "two"})])
        with patch.object(self.embedding, "embed_documents", side_effect=AssertionError("must not call")):
            for bad in ([], [Document("new", {"source": "other"})], [Document("new")]):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    self.store.replace_source("two", bad)
        self.assertEqual(self.store.as_retriever(k=10).invoke("q"), before)

    def test_replace_multiple_sources_as_one_batch_and_save(self):
        replacements = {"two": [Document("new two", {"source": "two"})],
                        "one": [Document("new one", {"source": "one"})],
                        "four": [Document("new four", {"source": "four"})]}
        with patch.object(self.embedding, "embed_documents", wraps=self.embedding.embed_documents) as embed:
            self.assertEqual(self.store.replace_sources(replacements), {"two": 2, "one": 1, "four": 0})
            embed.assert_called_once_with(["new two", "new one", "new four"])
        replacements["one"][0].text = "mutated"
        result = self.store.as_retriever(k=10).invoke("q")
        self.assertEqual([doc.text for doc in result], ["new one", "new two", "second", "new four"])
        self.assertEqual(self.store.replace_sources({}), {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            self.store.save_local(path, embedding_id="fixed")
            restored = InMemoryVectorStore.load_local(path, self.embedding, embedding_id="fixed")
            self.assertEqual(restored.as_retriever(k=10).invoke("q"), result)

    def test_failed_multiple_replacements_leave_all_sources_unchanged(self):
        before = self.store.as_retriever(k=10).invoke("q")
        replacements = {"one": [Document("new one", {"source": "one"})],
                        "two": [Document("new two", {"source": "two"})]}
        with patch.object(self.embedding, "embed_documents", return_value=[[1, 0], [0, 0]]):
            with self.assertRaises(ValueError):
                self.store.replace_sources(replacements)
        with patch.object(self.embedding, "embed_documents", side_effect=AssertionError("must not call")):
            for bad in ({"one": replacements["one"], "two": []},
                        {"one": replacements["one"], "two": [Document("bad", {"source": "wrong"})]},
                        {"one": replacements["one"], "two": ["bad"]},
                        {"": replacements["one"]}):
                with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                    self.store.replace_sources(bad)
        self.assertEqual(self.store.as_retriever(k=10).invoke("q"), before)


if __name__ == "__main__":
    unittest.main()
