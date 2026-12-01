"""Documents and character-based splitting."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class TextSplitter:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap

    def split_documents(self, documents: list[Document]) -> list[Document]:
        chunks = []
        for doc in documents:
            start = 0
            while start < len(doc.text):
                end = min(start + self.chunk_size, len(doc.text))
                chunks.append(Document(doc.text[start:end], {**doc.metadata, "start": start}))
                if end == len(doc.text):
                    break
                start = end - self.chunk_overlap
        return chunks
