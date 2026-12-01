import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smartlangchain import Document, HashEmbeddings, InMemoryVectorStore


class VectorPersistenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "index.json"
        self.embedding = HashEmbeddings(64)
        self.store = InMemoryVectorStore(self.embedding)
        self.store.add_documents([Document("检索文档", {"source": "a.md", "nested": [1, True, None]}),
                                  Document("提示模板", {"source": "b.md"})])

    def test_round_trip_without_reembedding(self):
        original = self.store.similarity_search_with_score("检索文档", k=2)
        self.store.save_local(self.path, embedding_id="hash-v1-64")
        with patch.object(self.embedding, "embed_documents", side_effect=AssertionError("should not re-embed")):
            restored = InMemoryVectorStore.load_local(self.path, self.embedding, embedding_id="hash-v1-64")
        actual = restored.similarity_search_with_score("检索文档", k=2)
        self.assertEqual([item[0] for item in actual], [item[0] for item in original])
        for (_, score), (_, expected) in zip(actual, original):
            self.assertAlmostEqual(score, expected)
        restored.add_documents([Document("新文档")])
        self.assertEqual(len(restored.similarity_search_with_score("文档", k=5)), 3)

    def test_empty_and_wrong_embedding_id(self):
        InMemoryVectorStore(self.embedding).save_local(self.path, embedding_id="hash-v1-64")
        empty = InMemoryVectorStore.load_local(self.path, self.embedding, embedding_id="hash-v1-64")
        self.assertEqual(empty.as_retriever().invoke("query"), [])
        with self.assertRaisesRegex(ValueError, "embedding_id"):
            InMemoryVectorStore.load_local(self.path, self.embedding, embedding_id="other")

    def test_rejects_corrupted_snapshots(self):
        self.store.save_local(self.path, embedding_id="model")
        original = json.loads(self.path.read_text(encoding="utf-8"))
        variants = []
        for field, value in [("version", 2), ("dimensions", 1), ("entries", "bad")]:
            variant = dict(original)
            variant[field] = value
            variants.append(variant)
        bad_vector = json.loads(json.dumps(original))
        bad_vector["entries"][0]["vector"] = [0] * 64
        variants.append(bad_vector)
        for variant in variants:
            self.path.write_text(json.dumps(variant), encoding="utf-8")
            with self.subTest(variant=variant), self.assertRaises((TypeError, ValueError)):
                InMemoryVectorStore.load_local(self.path, self.embedding, embedding_id="model")
        self.path.write_text('{"version":1,"version":1}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            InMemoryVectorStore.load_local(self.path, self.embedding, embedding_id="model")

    def test_failed_save_keeps_previous_file(self):
        self.store.save_local(self.path, embedding_id="model")
        before = self.path.read_bytes()
        self.store.add_documents([Document("其他", {"not_json": {1, 2}})])
        with self.assertRaises(TypeError):
            self.store.save_local(self.path, embedding_id="model")
        self.assertEqual(self.path.read_bytes(), before)
        clean = InMemoryVectorStore.load_local(self.path, self.embedding, embedding_id="model")
        with patch("smartlangchain.vectorstores.os.replace", side_effect=OSError("failed")):
            with self.assertRaises(OSError):
                clean.save_local(self.path, embedding_id="model")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ["index.json"])


if __name__ == "__main__":
    unittest.main()
