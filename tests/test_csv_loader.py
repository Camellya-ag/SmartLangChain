import csv
import tempfile
import unittest
from pathlib import Path

from smartlangchain import (BM25Retriever, CSVLoader, EnsembleRetriever, HashEmbeddings,
                            InMemoryVectorStore, TextSplitter)


class CSVLoaderTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "catalog.csv"

    def test_quoted_multiline_bom_and_retrieval(self):
        self.path.write_bytes(('\ufefftitle,description,category\r\n'
                               '检索,"查找,资料\r\n支持多行",guide\r\n\r\n'
                               '模板,组合提示,reference\r\n').encode("utf-8"))
        rows = CSVLoader(self.path, content_columns=("title", "description"),
                         metadata_columns=("category",)).load()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].text, "title: 检索\ndescription: 查找,资料\r\n支持多行")
        self.assertEqual(rows[0].metadata, {"source": str(self.path.resolve()), "row": 1, "category": "guide"})
        self.assertEqual(rows[1].metadata["row"], 2)
        self.assertEqual(BM25Retriever(rows, where={"category": "guide"}).invoke("检索")[0], rows[0])
        chunks = TextSplitter(100, 0).split_documents(rows)
        store = InMemoryVectorStore(HashEmbeddings())
        store.add_documents(chunks)
        self.assertEqual(store.as_retriever(where={"category": "guide"}).invoke("检索")[0].metadata["row"], 1)

    def test_delimiter_default_columns_and_empty_records(self):
        self.path.write_text("name;note\n甲;一\n乙;\n", encoding="utf-8")
        rows = CSVLoader(self.path, delimiter=";").load()
        self.assertEqual([row.text for row in rows], ["name: 甲\nnote: 一", "name: 乙\nnote: "])
        self.path.write_text("name,note\n", encoding="utf-8")
        self.assertEqual(CSVLoader(self.path).load(), [])

    def test_identical_rows_remain_distinct_in_hybrid_retrieval(self):
        self.path.write_text("title,category\n检索,guide\n检索,reference\n", encoding="utf-8")
        rows = CSVLoader(self.path, content_columns=("title",), metadata_columns=("category",)).load()
        chunks = TextSplitter(100, 0).split_documents(rows)
        lexical = BM25Retriever(chunks, k=2)
        store = InMemoryVectorStore(HashEmbeddings())
        store.add_documents(chunks)
        hybrid = EnsembleRetriever([lexical, store.as_retriever(k=2)], k=4)
        results = hybrid.invoke("检索")
        self.assertEqual([document.metadata["row"] for document in results], [1, 2])
        self.assertEqual([document.metadata["category"] for document in results], ["guide", "reference"])

    def test_invalid_headers_records_and_options(self):
        for content in ("", "name,name\na,b\n", "name,\na,b\n", "a,b\n1\n", "a,b\n1,2,3\n"):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    CSVLoader(self.path).load()
        self.path.write_text('a,b\n"unclosed,1\n', encoding="utf-8")
        with self.assertRaises(csv.Error):
            CSVLoader(self.path).load()
        self.path.write_text("a,b\n1,2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            CSVLoader(self.path, content_columns=("missing",)).load()
        for options in ({"content_columns": ()}, {"content_columns": ("a", "a")},
                        {"metadata_columns": ("row",)}, {"metadata_columns": ("start",)}, {"metadata_columns": ["a"]},
                        {"delimiter": "||"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CSVLoader(self.path, **options)


if __name__ == "__main__":
    unittest.main()
