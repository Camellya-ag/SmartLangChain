"""Documents and character-based splitting."""
from dataclasses import dataclass, field
from copy import deepcopy
from collections.abc import Iterable, Iterator
from typing import Any


@dataclass
class Document:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _base_offset(document: Document) -> int:
    if not isinstance(document, Document):
        raise TypeError("splitter expects Document objects")
    if not isinstance(document.text, str):
        raise TypeError("Document text must be a string")
    if not isinstance(document.metadata, dict):
        raise TypeError("Document metadata must be a dict")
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

    def split_documents(self, documents: Iterable[Document]) -> list[Document]:
        return list(self.iter_split_documents(documents))

    def iter_split_documents(self, documents: Iterable[Document]) -> Iterator[Document]:
        """Yield chunks one document at a time and close the upstream iterator."""
        iterator = iter(documents)
        try:
            for document in iterator:
                yield from self._split_one(document)
        finally:
            close = getattr(iterator, "close", None)
            if close:
                close()

    def _split_one(self, doc: Document) -> Iterator[Document]:
        base_offset = _base_offset(doc)
        start = 0
        while start < len(doc.text):
            end = min(start + self.chunk_size, len(doc.text))
            yield _chunk(doc, start, end, base_offset)
            if end == len(doc.text):
                break
            start = end - self.chunk_overlap


class BoundaryTextSplitter(TextSplitter):
    """Prefer configured text boundaries while retaining exact character offsets."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, *,
                 separators: tuple[str, ...] = ("\r\n\r\n", "\n\n", "\r\n", "\n", "。", "！", "？", ". ", " ")):
        super().__init__(chunk_size, chunk_overlap)
        if (not isinstance(separators, tuple) or not separators
                or any(not isinstance(separator, str) or not separator for separator in separators)):
            raise ValueError("separators must be a nonempty tuple of nonempty strings")
        self.separators = separators

    def _split_one(self, document: Document) -> Iterator[Document]:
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
            yield _chunk(document, start, end, base_offset)
            if end == len(document.text):
                break
            start = end - self.chunk_overlap
