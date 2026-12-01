import unittest

from smartlangchain import CachedEmbeddings, Document, Embeddings, InMemoryEmbeddingCache, InMemoryVectorStore


class CountingEmbeddings(Embeddings):
    def __init__(self):
        self.document_calls = []
        self.query_calls = []

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        return [1.0, float(len(text))]


class EmbeddingCacheTest(unittest.TestCase):
    def setUp(self):
        self.backend = CountingEmbeddings()
        self.cache = InMemoryEmbeddingCache(max_entries=4)
        self.model = CachedEmbeddings(self.backend, self.cache, namespace="model-v1")

    def test_dedup_order_and_query_document_separation(self):
        vectors = self.model.embed_documents(["aa", "b", "aa"])
        self.assertEqual(vectors, [[2.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
        self.assertEqual(self.backend.document_calls, [["aa", "b"]])
        vectors[0][0] = 99
        self.assertEqual(self.model.embed_documents(["aa"]), [[2.0, 1.0]])
        self.assertEqual(self.model.embed_query("aa"), [1.0, 2.0])
        self.assertEqual(self.model.embed_query("aa"), [1.0, 2.0])
        self.assertEqual(self.backend.query_calls, ["aa"])
        self.assertEqual(len(self.cache), 3)

    def test_namespace_lru_and_eviction_during_batch(self):
        cache = InMemoryEmbeddingCache(max_entries=2)
        model = CachedEmbeddings(self.backend, cache, namespace="first")
        model.embed_documents(["a", "bb"])
        self.assertEqual(model.embed_documents(["a", "ccc", "dddd"]), [[1.0, 1.0], [3.0, 1.0], [4.0, 1.0]])
        self.assertEqual(len(cache), 2)
        model.embed_documents(["a"])
        self.assertEqual(self.backend.document_calls[-1], ["a"])
        other = CachedEmbeddings(self.backend, cache, namespace="second")
        other.embed_documents(["a"])
        self.assertEqual(self.backend.document_calls[-1], ["a"])
        cache.clear()
        self.assertEqual(len(cache), 0)

    def test_bad_batch_does_not_cache_partial_results(self):
        class Broken(CountingEmbeddings):
            def embed_documents(self, texts):
                return [[1, 2], [1, float("nan")]]

        broken = CachedEmbeddings(Broken(), self.cache, namespace="bad")
        with self.assertRaises(ValueError):
            broken.embed_documents(["one", "two"])
        self.assertEqual(len(self.cache), 0)

        class Mixed(CountingEmbeddings):
            def embed_documents(self, texts):
                return [[1, 2], [1, 2, 3]]

        with self.assertRaises(ValueError):
            CachedEmbeddings(Mixed(), self.cache, namespace="mixed").embed_documents(["a", "b"])
        self.assertEqual(len(self.cache), 0)

    def test_vector_store_uses_cache(self):
        store = InMemoryVectorStore(self.model)
        store.add_documents([Document("hello"), Document("hello")])
        store.as_retriever().invoke("question")
        store.as_retriever().invoke("question")
        self.assertEqual(self.backend.document_calls, [["hello"]])
        self.assertEqual(self.backend.query_calls, ["question"])

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            InMemoryEmbeddingCache(max_entries=True)
        with self.assertRaises(ValueError):
            CachedEmbeddings(self.backend, self.cache, namespace=" ")
        with self.assertRaises(TypeError):
            self.model.embed_documents(["ok", 1])
        self.assertEqual(self.model.embed_documents([]), [])
        self.assertEqual(self.backend.document_calls, [])


if __name__ == "__main__":
    unittest.main()
