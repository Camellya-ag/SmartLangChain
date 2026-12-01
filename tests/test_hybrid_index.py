import asyncio
import threading
import unittest
from unittest.mock import patch

from smartlangchain import Document, Embeddings, InMemoryHybridIndex


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1, 0] for text in texts]

    def embed_query(self, text):
        return [1, 0]


class HybridIndexTest(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_options_do_not_call_embedding_service(self):
        embeddings = FixedEmbeddings()
        invalid_options = [{"k": 0}, {"weights": [0, 0]}, {"min_score": 2}, {"candidate_k": 0}]
        with patch.object(embeddings, "embed_documents", wraps=embeddings.embed_documents) as embed:
            for options in invalid_options:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    InMemoryHybridIndex([Document("资料")], embeddings, **options)
            embed.assert_not_called()

    async def test_replace_delete_and_filter(self):
        documents = [Document("apple old", {"source": "a", "group": "public"}),
                     Document("apple other", {"source": "b", "group": "private"})]
        where = {"group": {"$in": ["public"]}}
        index = InMemoryHybridIndex(documents, FixedEmbeddings(), k=5, where=where)
        where["group"]["$in"].clear()
        self.assertEqual([doc.text for doc in index.invoke("apple")], ["apple old"])
        replacements = {"a": [Document("apple new", {"source": "a", "group": "public"})],
                        "c": [Document("apple added", {"source": "c", "group": "public"})]}
        self.assertEqual(index.replace_sources(replacements), {"a": 1, "c": 0})
        replacements["a"][0].text = "mutated"
        result = index.invoke("apple")
        self.assertEqual({doc.text for doc in result}, {"apple new", "apple added"})
        self.assertEqual(await index.ainvoke("apple"), result)
        self.assertEqual(index.delete_sources(["a", "missing"]), 1)
        self.assertEqual([doc.text for doc in index.invoke("apple")], ["apple added"])

    async def test_failed_embedding_does_not_change_either_branch(self):
        embeddings = FixedEmbeddings()
        index = InMemoryHybridIndex([Document("apple old", {"source": "a"})], embeddings)
        before = index.invoke("apple")
        with patch.object(embeddings, "embed_documents", return_value=[[0, 0]]):
            with self.assertRaises(ValueError):
                index.replace_sources({"a": [Document("banana new", {"source": "a"})]})
        self.assertEqual(index.invoke("apple"), before)
        self.assertEqual(await index.ainvoke("apple"), before)
        with self.assertRaises(ValueError):
            index.replace_sources({"a": [Document("wrong", {"source": "b"})]})
        self.assertEqual(index.invoke("apple"), before)

    async def test_inflight_retrieval_uses_original_view(self):
        entered = threading.Event()
        release = threading.Event()

        class BlockingEmbeddings(FixedEmbeddings):
            def embed_query(self, text):
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("query was not released")
                return [1, 0]

        index = InMemoryHybridIndex([Document("apple old", {"source": "a"})], BlockingEmbeddings())
        task = asyncio.create_task(index.ainvoke("apple"))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            index.replace_sources({"a": [Document("apple new", {"source": "a"})]})
        finally:
            release.set()
        self.assertEqual([doc.text for doc in await task], ["apple old"])
        self.assertEqual([doc.text for doc in index.invoke("apple")], ["apple new"])


if __name__ == "__main__":
    unittest.main()
