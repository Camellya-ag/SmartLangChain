import unittest

from smartlangchain import Document, Embeddings, HashEmbeddings, InMemoryVectorStore


class FixedEmbeddings(Embeddings):
    def __init__(self):
        self.vectors = {"east": [1, 0], "north": [0, 1], "west": [-1, 0],
                        "diagonal": [1, 1], "zero": [0, 0], "invalid": [1, float("nan")]}

    def embed_documents(self, texts):
        return [self.vectors[text] for text in texts]

    def embed_query(self, text):
        return self.vectors[text]


class VectorTest(unittest.TestCase):
    def setUp(self):
        self.model = FixedEmbeddings()
        self.store = InMemoryVectorStore(self.model)

    def test_rank_scores_filter_and_chain(self):
        self.store.add_documents([Document("north"), Document("east"), Document("west"), Document("diagonal")])
        results = self.store.similarity_search_with_score("east", k=4)
        self.assertEqual([doc.text for doc, _ in results], ["east", "diagonal", "north", "west"])
        self.assertAlmostEqual(results[0][1], 1)
        self.assertAlmostEqual(results[-1][1], -1)
        retriever = self.store.as_retriever(k=4, min_score=0.1)
        self.assertEqual([doc.text for doc in retriever.invoke("east")], ["east", "diagonal"])
        self.assertEqual((retriever | (lambda docs: docs[0].text)).invoke("east"), "east")

    def test_failed_add_is_atomic_and_dimensions_checked(self):
        self.store.add_documents([Document("east")])
        with self.assertRaises(ValueError):
            self.store.add_documents([Document("north"), Document("zero")])
        with self.assertRaises(ValueError):
            self.store.add_documents([Document("invalid")])
        self.model.vectors["north"] = [1, 2, 3]
        with self.assertRaises(ValueError):
            self.store.add_documents([Document("north")])
        self.assertEqual([doc.text for doc, _ in self.store.similarity_search_with_score("east")], ["east"])
        self.model.vectors["east"] = [1, 2, 3]
        with self.assertRaises(ValueError):
            self.store.as_retriever().invoke("east")

    def test_snapshot_and_empty_store(self):
        self.assertEqual(self.store.as_retriever().invoke("unknown"), [])
        original = Document("east", {"nested": {"a": 1}})
        self.store.add_documents([original])
        original.text = "north"
        original.metadata["nested"]["a"] = 2
        result = self.store.as_retriever().invoke("east")[0]
        self.assertEqual((result.text, result.metadata["nested"]["a"]), ("east", 1))
        result.metadata["nested"]["a"] = 3
        self.assertEqual(self.store.as_retriever().invoke("east")[0].metadata["nested"]["a"], 1)

    def test_validation_and_hash_embeddings(self):
        self.assertEqual(HashEmbeddings(32).embed_query("Hello 世界"), HashEmbeddings(32).embed_query("hello 世界"))
        with self.assertRaises(ValueError):
            self.store.as_retriever(k=0)
        with self.assertRaises(ValueError):
            self.store.as_retriever(min_score=float("nan"))
        self.store.add_documents([Document("east")])
        with self.assertRaises(ValueError):
            self.store.as_retriever().invoke("zero")


if __name__ == "__main__":
    unittest.main()
