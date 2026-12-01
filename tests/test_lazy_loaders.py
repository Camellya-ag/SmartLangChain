import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smartlangchain import CSVLoader, DirectoryLoader, Document, DocumentLoader, JSONLinesLoader, TextLoader


class LazyLoaderTest(unittest.TestCase):
    def test_record_loaders_yield_before_later_errors_and_close_files(self):
        cases = [(CSVLoader("data.csv"), "name\nfirst\nsecond,extra\n", "name: first"),
                 (JSONLinesLoader("data.jsonl"), '{"text":"first"}\ninvalid\n', "first")]
        for loader, content, expected in cases:
            with self.subTest(loader=type(loader).__name__):
                file = io.StringIO(content)
                with patch.object(Path, "open", return_value=file):
                    iterator = loader.lazy_load()
                    self.assertEqual(next(iterator).text, expected)
                    self.assertFalse(file.closed)
                    with self.assertRaises(ValueError):
                        next(iterator)
                    self.assertTrue(file.closed)
                file = io.StringIO(content)
                with patch.object(Path, "open", return_value=file):
                    iterator = loader.lazy_load()
                    next(iterator)
                    iterator.close()
                    self.assertTrue(file.closed)

    def test_load_and_lazy_load_match_and_directory_reads_one_file_at_a_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("first", encoding="utf-8")
            (root / "b.txt").write_bytes(b"\xff")
            loader = DirectoryLoader(root)
            iterator = loader.lazy_load()
            self.assertEqual(next(iterator).text, "first")
            with self.assertRaises(UnicodeDecodeError):
                next(iterator)
            with self.assertRaises(UnicodeDecodeError):
                loader.load()
            (root / "b.txt").write_text("second", encoding="utf-8")
            self.assertEqual(list(loader.lazy_load()), loader.load())
            self.assertEqual(list(TextLoader(root / "a.txt").lazy_load()), TextLoader(root / "a.txt").load())

    def test_legacy_custom_loader_remains_compatible(self):
        class LegacyLoader(DocumentLoader):
            def load(self):
                return [Document("legacy")]
        self.assertEqual(list(LegacyLoader().lazy_load()), [Document("legacy")])


if __name__ == "__main__":
    unittest.main()
