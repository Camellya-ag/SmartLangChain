"""A small, explicit in-memory vector index with cosine similarity."""
from collections.abc import Sequence
from copy import deepcopy
import math
from numbers import Real

from .core import Runnable
from .documents import Document
from .embeddings import Embeddings


def _validate_search_options(k: int, min_score: float | None) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    if min_score is not None and (isinstance(min_score, bool) or not isinstance(min_score, Real)
                                  or not -1 <= min_score <= 1):
        raise ValueError("min_score must be between -1 and 1")


def _normalized(vector: Sequence[float], dimensions: int | None = None) -> tuple[float, ...]:
    if not isinstance(vector, (list, tuple)) or not vector:
        raise ValueError("Embedding must be a nonempty list or tuple")
    if dimensions is not None and len(vector) != dimensions:
        raise ValueError("Embedding dimensions do not match the index")
    numbers = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("Embedding values must be real numbers")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError("Embedding values must be finite") from exc
        if not math.isfinite(number):
            raise ValueError("Embedding values must be finite")
        numbers.append(number)
    # Scale first so very large finite inputs cannot overflow the norm.
    scale = max(abs(number) for number in numbers)
    if scale == 0:
        raise ValueError("Embedding must not be a zero vector")
    scaled = [number / scale for number in numbers]
    norm = math.hypot(*scaled)
    return tuple(number / norm for number in scaled)


class InMemoryVectorStore:
    """Exact cosine search. The caller owns the embedding model and its lifecycle."""

    def __init__(self, embeddings: Embeddings):
        if not isinstance(embeddings, Embeddings):
            raise TypeError("embeddings must implement Embeddings")
        self.embeddings = embeddings
        self._dimensions: int | None = None
        self._entries: list[tuple[Document, tuple[float, ...]]] = []

    def add_documents(self, documents: list[Document]) -> None:
        if not isinstance(documents, list) or not all(isinstance(doc, Document) for doc in documents):
            raise TypeError("documents must be a list of Document objects")
        if not documents:
            return
        snapshots = deepcopy(documents)
        if any(not isinstance(doc.text, str) for doc in snapshots):
            raise TypeError("Document text must be a string")
        vectors = self.embeddings.embed_documents([doc.text for doc in snapshots])
        if not isinstance(vectors, (list, tuple)) or len(vectors) != len(snapshots):
            raise ValueError("Embedding provider must return one vector per document")
        pending = []
        dimensions = self._dimensions
        for doc, vector in zip(snapshots, vectors):
            normalized = _normalized(vector, dimensions)
            if dimensions is None:
                dimensions = len(normalized)
            pending.append((doc, normalized))
        self._entries.extend(pending)
        self._dimensions = dimensions

    def similarity_search_with_score(self, query: str, *, k: int = 4,
                                     min_score: float | None = None) -> list[tuple[Document, float]]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        _validate_search_options(k, min_score)
        if not self._entries:
            return []
        query_vector = _normalized(self.embeddings.embed_query(query), self._dimensions)
        ranked = []
        for index, (document, vector) in enumerate(self._entries):
            score = max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(query_vector, vector))))
            if min_score is None or score >= min_score:
                ranked.append((score, index, document))
        ranked.sort(key=lambda entry: (-entry[0], entry[1]))
        return [(deepcopy(document), score) for score, _, document in ranked[:k]]

    def as_retriever(self, *, k: int = 4, min_score: float | None = None) -> "VectorStoreRetriever":
        return VectorStoreRetriever(self, k=k, min_score=min_score)


class VectorStoreRetriever(Runnable):
    def __init__(self, store: InMemoryVectorStore, *, k: int = 4, min_score: float | None = None):
        if not isinstance(store, InMemoryVectorStore):
            raise TypeError("store must be an InMemoryVectorStore")
        _validate_search_options(k, min_score)
        self.store, self.k, self.min_score = store, k, min_score

    def invoke(self, value: str) -> list[Document]:
        return [doc for doc, _ in self.store.similarity_search_with_score(value, k=self.k, min_score=self.min_score)]
