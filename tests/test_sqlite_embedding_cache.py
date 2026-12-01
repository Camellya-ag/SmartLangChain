import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from smartlangchain import CachedEmbeddings, Embeddings, SQLiteEmbeddingCache


class CountingEmbeddings(Embeddings):
    def __init__(self):
        self.documents, self.queries = [], []

    def embed_documents(self, texts):
        self.documents.append(list(texts))
        return [[len(text), 1] for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return [1, len(text)]


class SQLiteEmbeddingCacheTest(unittest.TestCase):
    def test_reopen_namespace_and_query_separation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.sqlite"
            backend = CountingEmbeddings()
            cache = SQLiteEmbeddingCache(path)
            model = CachedEmbeddings(backend, cache, namespace="v1")
            self.assertEqual(model.embed_documents(["same", "other", "same"]), [[4, 1], [5, 1], [4, 1]])
            self.assertEqual(model.embed_query("same"), [1, 4])
            reopened = SQLiteEmbeddingCache(path)
            model = CachedEmbeddings(backend, reopened, namespace="v1")
            self.assertEqual(model.embed_documents(["same"]), [[4, 1]])
            self.assertEqual(model.embed_query("same"), [1, 4])
            self.assertEqual((backend.documents, backend.queries), ([["same", "other"]], ["same"]))
            CachedEmbeddings(backend, reopened, namespace="v2").embed_documents(["same"])
            self.assertEqual(len(reopened), 4)
            reopened.clear()
            self.assertEqual(len(cache), 0)

    def test_invalid_batch_and_corrupt_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.sqlite"
            cache = SQLiteEmbeddingCache(path)

            class BadEmbeddings(CountingEmbeddings):
                def embed_documents(self, texts):
                    return [[1, 2], [1, float("nan")]]

            with self.assertRaises(ValueError):
                CachedEmbeddings(BadEmbeddings(), cache, namespace="bad").embed_documents(["a", "b"])
            self.assertEqual(len(cache), 0)
            model = CachedEmbeddings(CountingEmbeddings(), cache, namespace="v1")
            model.embed_documents(["a"])
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("UPDATE smartlangchain_embedding_cache SET vector = ?", ("[NaN]",))
            with self.assertRaisesRegex(ValueError, "Invalid embedding cache entry"):
                model.embed_documents(["a"])

    def test_sqlite_write_failure_rolls_back_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.sqlite"
            cache = SQLiteEmbeddingCache(path)
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("""CREATE TRIGGER reject_second BEFORE INSERT ON smartlangchain_embedding_cache
                    WHEN (SELECT COUNT(*) FROM smartlangchain_embedding_cache) > 0
                    BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
            model = CachedEmbeddings(CountingEmbeddings(), cache, namespace="v1")
            with self.assertRaises(sqlite3.IntegrityError):
                model.embed_documents(["first", "second"])
            self.assertEqual(len(cache), 0)

    def test_invalid_path_and_timeout(self):
        for path in ("", ":memory:", "file:example"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                SQLiteEmbeddingCache(path)
        with tempfile.TemporaryDirectory() as directory:
            for timeout in (0, True, float("inf")):
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    SQLiteEmbeddingCache(Path(directory) / "cache.sqlite", timeout=timeout)


if __name__ == "__main__":
    unittest.main()
