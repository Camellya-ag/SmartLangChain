import tempfile
import unittest
from pathlib import Path

from smartlangchain import DirectoryLoader, HashEmbeddings, InMemoryVectorStore, TextLoader, TextSplitter


class LoadersTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        (self.path / "a.md").write_bytes("检索文档\r\n第二行".encode("utf-8"))
        (self.path / "b.TXT").write_text("提示模板", encoding="utf-8")
        (self.path / "ignored.pdf").write_bytes(b"not a PDF")
        (self.path / "nested").mkdir()
        (self.path / "nested" / "c.md").write_text("向量索引", encoding="utf-8")

    def test_text_preserves_line_endings_and_source(self):
        document = TextLoader(self.path / "a.md").load()[0]
        self.assertEqual(document.text, "检索文档\r\n第二行")
        self.assertEqual(document.metadata["source"], str((self.path / "a.md").resolve()))
        self.assertEqual(TextSplitter(4, 0).split_documents([document])[0].metadata["source"], document.metadata["source"])

    def test_directory_to_vector_retrieval(self):
        documents = DirectoryLoader(self.path).load()
        self.assertEqual([Path(doc.metadata["source"]).name for doc in documents], ["a.md", "b.TXT", "c.md"])
        self.assertEqual(len(DirectoryLoader(self.path, recursive=False).load()), 2)
        self.assertEqual(len(DirectoryLoader(self.path, extensions=(".md",)).load()), 2)
        store = InMemoryVectorStore(HashEmbeddings())
        store.add_documents(TextSplitter(50, 0).split_documents(documents))
        result = store.as_retriever(k=1).invoke("向量索引")[0]
        self.assertEqual(Path(result.metadata["source"]).name, "c.md")

    def test_errors_are_reported_without_silent_skips(self):
        with self.assertRaises(FileNotFoundError):
            DirectoryLoader(self.path / "missing").load()
        with self.assertRaises(NotADirectoryError):
            DirectoryLoader(self.path / "a.md").load()
        with self.assertRaises(ValueError):
            DirectoryLoader(self.path, extensions=("txt",))
        (self.path / "bad.txt").write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            DirectoryLoader(self.path).load()

    def test_directory_does_not_follow_symlinks(self):
        try:
            (self.path / "linked.md").symlink_to(self.path / "a.md")
            (self.path / "linked_dir").symlink_to(self.path / "nested", target_is_directory=True)
        except OSError:
            self.skipTest("Creating symbolic links is not available")
        documents = DirectoryLoader(self.path).load()
        self.assertEqual(len(documents), 3)


if __name__ == "__main__":
    unittest.main()
