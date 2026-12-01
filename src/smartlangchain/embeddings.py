"""Interfaces for converting text to numeric vectors."""
from abc import ABC, abstractmethod
import hashlib
import re


class Embeddings(ABC):
    """Document and query vectors must share a fixed-dimensional space."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in input order."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed one query in the same space as the documents."""


class HashEmbeddings(Embeddings):
    """Deterministic, offline lexical hashing for demonstrations, not semantic AI."""

    def __init__(self, dimensions: int = 128):
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
            raise ValueError("dimensions must be a positive integer")
        self.dimensions = dimensions

    def embed_query(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise TypeError("Embedding input must be a string")
        vector = [0.0] * self.dimensions
        for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % self.dimensions
            vector[index] += 1.0 if digest[8] & 1 else -1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]
