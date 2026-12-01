import tempfile
import unittest
from pathlib import Path

from smartlangchain import (BM25Retriever, EnsembleRetriever, HashEmbeddings, InMemoryVectorStore,
                            JSONLinesLoader, TextSplitter)


class JSONLinesLoaderTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "docs.jsonl"

    def test_records_metadata_and_hybrid_retrieval(self):
        self.path.write_bytes(('\ufeff{"body":"检索\\n文档","category":"guide","active":true}\n'
                               '\n{"body":"检索\\n文档","category":"reference","active":false}\n').encode("utf-8"))
        rows = JSONLinesLoader(self.path, text_key="body", metadata_keys=("category", "active")).load()
        self.assertEqual([row.text for row in rows], ["检索\n文档", "检索\n文档"])
        self.assertEqual(rows[0].metadata, {"source": str(self.path.resolve()), "row": 1, "line": 1,
                                            "category": "guide", "active": True})
        self.assertEqual((rows[1].metadata["row"], rows[1].metadata["line"]), (2, 3))
        chunks = TextSplitter(10, 0).split_documents(rows)
        store = InMemoryVectorStore(HashEmbeddings())
        store.add_documents(chunks)
        fused = EnsembleRetriever([BM25Retriever(chunks, k=2), store.as_retriever(k=2)], k=4)
        self.assertEqual([doc.metadata["row"] for doc in fused.invoke("检索")], [1, 2])
        self.assertEqual(BM25Retriever(chunks, where={"active": False}).invoke("检索")[0].metadata["row"], 2)

    def test_errors_have_line_numbers_without_source_text(self):
        invalid_records = ('not-json secret', '{"text":"secret","text":"duplicate"}',
                           '{"text":"secret","nested":{"x":1,"x":2}}',
                           '{"text":"secret","value":NaN}', '{"text":"secret","value":1e999}',
                           '[]', '{"text":null}', '{"other":"secret"}')
        for record in invalid_records:
            self.path.write_text('{"text":"valid"}\n\n' + record + '\n', encoding="utf-8")
            with self.subTest(record=record), self.assertRaises(ValueError) as caught:
                JSONLinesLoader(self.path).load()
            self.assertIn("line 3", str(caught.exception))
            self.assertNotIn("secret", str(caught.exception))

    def test_metadata_and_configuration_validation(self):
        self.path.write_text('{"text":"x","group":[1]}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            JSONLinesLoader(self.path, metadata_keys=("group",)).load()
        with self.assertRaises(ValueError):
            JSONLinesLoader(self.path, metadata_keys=("missing",)).load()
        for options in ({"text_key": ""}, {"metadata_keys": ["group"]},
                        {"metadata_keys": ("row",)}, {"metadata_keys": ("line",)},
                        {"metadata_keys": ("group", "group")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                JSONLinesLoader(self.path, **options)
        self.path.write_text(" \n", encoding="utf-8")
        self.assertEqual(JSONLinesLoader(self.path).load(), [])


if __name__ == "__main__":
    unittest.main()
