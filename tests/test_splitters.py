import unittest

from smartlangchain import BoundaryTextSplitter, Document, TextSplitter


class BoundarySplitterTest(unittest.TestCase):
    def assert_coverage(self, text, chunks, overlap, max_size):
        self.assertTrue(all(0 < len(chunk.text) <= max_size for chunk in chunks))
        for chunk in chunks:
            start = chunk.metadata["start"]
            self.assertEqual(chunk.text, text[start:start + len(chunk.text)])
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(current.metadata["start"], previous.metadata["start"] + len(previous.text) - overlap)
        self.assertEqual(chunks[-1].metadata["start"] + len(chunks[-1].text), len(text))

    def test_prefers_paragraph_then_sentence_with_offsets(self):
        text = "第一段。\n\n第二段是较长内容。末尾内容。"
        chunks = BoundaryTextSplitter(12, 2).split_documents([Document(text, {"source": "guide"})])
        self.assertEqual(chunks[0].text, "第一段。\n\n")
        self.assertTrue(all(chunk.metadata["source"] == "guide" for chunk in chunks))
        self.assert_coverage(text, chunks, 2, 12)

    def test_long_text_without_separators_falls_back_and_short_text_stays_whole(self):
        splitter = BoundaryTextSplitter(5, 2)
        chunks = splitter.split_documents([Document("abcdefghijkl")])
        self.assertEqual([chunk.text for chunk in chunks], ["abcde", "defgh", "ghijk", "jkl"])
        self.assert_coverage("abcdefghijkl", chunks, 2, 5)
        self.assertEqual(splitter.split_documents([Document("短句。")])[0].text, "短句。")
        self.assertEqual(splitter.split_documents([Document("")]), [])

    def test_custom_boundaries_and_high_overlap_make_progress(self):
        text = "a|b|c|d|e|f|g"
        chunks = BoundaryTextSplitter(5, 4, separators=("|",)).split_documents([Document(text)])
        self.assert_coverage(text, chunks, 4, 5)
        self.assertEqual([chunk.metadata["start"] for chunk in chunks], list(range(len(chunks))))

    def test_invalid_configuration(self):
        for size, overlap in [(True, 0), (2.5, 0), (5, 0.5), (5, True), (5, 5), (0, 0)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                TextSplitter(size, overlap)
        for separators in [(), ("",), ("x", None), ["x"]]:
            with self.subTest(separators=separators), self.assertRaises(ValueError):
                BoundaryTextSplitter(10, 1, separators=separators)


if __name__ == "__main__":
    unittest.main()
