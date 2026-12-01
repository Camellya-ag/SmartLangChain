"""Documents and character-based splitting."""
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any


@dataclass
class Document:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _base_offset(document: Document) -> int:
    offset = document.metadata.get("start", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Document metadata start must be a nonnegative integer")
    return offset


def _chunk(document: Document, start: int, end: int, base_offset: int) -> Document:
    metadata = deepcopy(document.metadata)
    metadata["start"] = base_offset + start
    return Document(document.text[start:end], metadata)


class TextSplitter:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if (isinstance(chunk_size, bool) or not isinstance(chunk_size, int)
                or isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int)
                or chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size):
            raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap

    def split_documents(self, documents: list[Document]) -> list[Document]:
        chunks = []
        for doc in documents:
            base_offset = _base_offset(doc)
            start = 0
            while start < len(doc.text):
                end = min(start + self.chunk_size, len(doc.text))
                chunks.append(_chunk(doc, start, end, base_offset))
                if end == len(doc.text):
                    break
                start = end - self.chunk_overlap
        return chunks


class BoundaryTextSplitter(TextSplitter):
    """Prefer configured text boundaries while retaining exact character offsets."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, *,
                 separators: tuple[str, ...] = ("\r\n\r\n", "\n\n", "\r\n", "\n", "。", "！", "？", ". ", " ")):
        super().__init__(chunk_size, chunk_overlap)
        if (not isinstance(separators, tuple) or not separators
                or any(not isinstance(separator, str) or not separator for separator in separators)):
            raise ValueError("separators must be a nonempty tuple of nonempty strings")
        self.separators = separators

    def split_documents(self, documents: list[Document]) -> list[Document]:
        chunks = []
        for document in documents:
            base_offset = _base_offset(document)
            start = 0
            while start < len(document.text):
                end = min(start + self.chunk_size, len(document.text))
                if end < len(document.text):
                    for separator in self.separators:
                        position = document.text.rfind(separator, start, end)
                        boundary = position + len(separator)
                        if position >= 0 and boundary > start + self.chunk_overlap:
                            end = boundary
                            break
                chunks.append(_chunk(document, start, end, base_offset))
                if end == len(document.text):
                    break
                start = end - self.chunk_overlap
        return chunks
