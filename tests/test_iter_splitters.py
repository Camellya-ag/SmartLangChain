import io
import unittest
from pathlib import Path
from unittest.mock import patch

from smartlangchain import BoundaryTextSplitter, Document, JSONLinesLoader, TextSplitter


class IncrementalSplitterTest(unittest.TestCase):
    def test_same_chunks_and_offsets_as_eager_split(self):
        documents = [Document("第一段。第二段。", {"source": "a", "start": 3, "nested": [1]}),
                     Document("abcde", {"source": "b"})]
        for splitter in (TextSplitter(4, 1), BoundaryTextSplitter(4, 1)):
            with self.subTest(splitter=type(splitter).__name__):
                self.assertEqual(list(splitter.iter_split_documents(iter(documents))), splitter.split_documents(documents))

    def test_incremental_consumption_and_upstream_close(self):
        consumed, closed = [], []
        def source():
            try:
                consumed.append("first")
                yield Document("abcdefgh")
                consumed.append("second")
                yield Document("later")
            finally:
                closed.append(True)

        for splitter in (TextSplitter(4, 1), BoundaryTextSplitter(4, 1)):
            consumed.clear()
            closed.clear()
            chunks = splitter.iter_split_documents(source())
            self.assertEqual(next(chunks).text, "abcd")
            self.assertEqual(consumed, ["first"])
            chunks.close()
            self.assertEqual(closed, [True])
            self.assertEqual(consumed, ["first"])

    def test_loader_file_closes_when_splitter_stops_or_fails(self):
        loader = JSONLinesLoader("docs.jsonl")
        for splitter in (TextSplitter(4, 1), BoundaryTextSplitter(4, 1)):
            file = io.StringIO('{"text":"abcdef"}\ninvalid\n')
            with patch.object(Path, "open", return_value=file):
                chunks = splitter.iter_split_documents(loader.lazy_load())
                self.assertEqual(next(chunks).text, "abcd")
                chunks.close()
                self.assertTrue(file.closed)
            file = io.StringIO('{"text":"abc"}\ninvalid\n')
            with patch.object(Path, "open", return_value=file):
                chunks = splitter.iter_split_documents(loader.lazy_load())
                self.assertEqual(next(chunks).text, "abc")
                with self.assertRaises(ValueError):
                    next(chunks)
                self.assertTrue(file.closed)

    def test_invalid_document_closes_upstream(self):
        for splitter in (TextSplitter(4, 1), BoundaryTextSplitter(4, 1)):
            for value in ("not a document", Document(["not text"]), Document("text", None)):
                closed = []

                def source():
                    try:
                        yield value
                    finally:
                        closed.append(True)

                with self.subTest(splitter=type(splitter).__name__, value=value), self.assertRaises(TypeError):
                    list(splitter.iter_split_documents(source()))
                self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
