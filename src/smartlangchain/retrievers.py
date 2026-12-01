"""Lexical and rank-fusion retrievers."""
import math
import re
from collections import Counter
from collections.abc import Callable, Hashable
from copy import deepcopy
from numbers import Real
from .core import Runnable, _gather_strict, as_runnable
from .documents import Document


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
    return words


class InMemoryRetriever(Runnable):
    """Offline lexical search over snapshots of the supplied documents."""

    def __init__(self, documents: list[Document], k: int = 4):
        self.k = k
        self._documents: list[Document] = []
        self._vectors: list[Counter] = []
        self.add_documents(documents)

    @property
    def k(self) -> int:
        return self._k

    @k.setter
    def k(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("k must be a positive integer")
        self._k = value

    @property
    def documents(self) -> list[Document]:
        """Return a snapshot; use add_documents to update the index."""
        return deepcopy(self._documents)

    @property
    def vectors(self) -> list[Counter]:
        return deepcopy(self._vectors)

    def add_documents(self, documents: list[Document]) -> None:
        """Index a batch only after all inputs have been validated and copied."""
        if not isinstance(documents, list) or not all(isinstance(document, Document) for document in documents):
            raise TypeError("documents must be a list of Document objects")
        snapshots = deepcopy(documents)
        if not all(isinstance(document.text, str) for document in snapshots):
            raise TypeError("Document text must be a string")
        vectors = [Counter(_tokens(document.text)) for document in snapshots]
        self._documents.extend(snapshots)
        self._vectors.extend(vectors)

    def invoke(self, value: str) -> list[Document]:
        if not isinstance(value, str):
            raise TypeError("InMemoryRetriever expects a string query")
        query = Counter(_tokens(value))
        query_norm = math.sqrt(sum(n * n for n in query.values()))
        if not query_norm:
            return []
        ranked = []
        for index, vector in enumerate(self._vectors):
            norm = math.sqrt(sum(n * n for n in vector.values()))
            score = sum(n * vector.get(term, 0) for term, n in query.items()) / (query_norm * norm) if norm else 0
            if score > 0:
                ranked.append((score, index))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [deepcopy(self._documents[index]) for _, index in ranked[:self.k]]


def _default_document_key(document: Document) -> Hashable:
    """Group identical text from the same source and character offset."""
    if not isinstance(document.metadata, dict):
        raise TypeError("Document metadata must be a dict")
    source, start = document.metadata.get("source"), document.metadata.get("start")
    return (document.text, source if isinstance(source, str) else None,
            start if type(start) is int else None)


class EnsembleRetriever(Runnable):
    """Fuse ranked lists with weighted reciprocal rank fusion (RRF)."""

    def __init__(self, retrievers: list[Runnable], *, weights: list[float] | None = None,
                 k: int = 4, rank_constant: int = 60,
                 key: Callable[[Document], Hashable] | None = None):
        if not isinstance(retrievers, list) or not retrievers:
            raise ValueError("retrievers must be a nonempty list")
        self.retrievers = tuple(as_runnable(retriever) for retriever in retrievers)
        if weights is None:
            weights = [1.0] * len(retrievers)
        if not isinstance(weights, list) or len(weights) != len(retrievers):
            raise ValueError("weights must have one value per retriever")
        converted = []
        for weight in weights:
            if isinstance(weight, bool) or not isinstance(weight, Real):
                raise ValueError("weights must be nonnegative finite numbers")
            try:
                weight = float(weight)
            except OverflowError as exc:
                raise ValueError("weights must be nonnegative finite numbers") from exc
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("weights must be nonnegative finite numbers")
            converted.append(weight)
        maximum = max(converted)
        if maximum == 0:
            raise ValueError("at least one weight must be positive")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        if isinstance(rank_constant, bool) or not isinstance(rank_constant, int) or rank_constant < 0:
            raise ValueError("rank_constant must be a nonnegative integer")
        try:
            if not math.isfinite(float(rank_constant)):
                raise ValueError("rank_constant is too large")
        except OverflowError as exc:
            raise ValueError("rank_constant is too large") from exc
        if key is not None and not callable(key):
            raise TypeError("key must be callable")
        self.weights = tuple(weight / maximum for weight in converted)
        self.k, self.rank_constant = k, rank_constant
        self.key = _default_document_key if key is None else key

    def _fuse(self, results: list[list[Document]]) -> list[Document]:
        scores: dict[Hashable, float] = {}
        documents: dict[Hashable, Document] = {}
        for weight, retrieved in zip(self.weights, results):
            if not isinstance(retrieved, list) or not all(isinstance(doc, Document) and isinstance(doc.text, str)
                                                           for doc in retrieved):
                raise TypeError("each retriever must return a list of Documents with string text")
            seen = set()
            for rank, document in enumerate(retrieved, start=1):
                identity = self.key(document)
                try:
                    hash(identity)
                except TypeError as exc:
                    raise TypeError("document key must be hashable") from exc
                if identity in seen:
                    continue
                seen.add(identity)
                if identity not in documents:
                    documents[identity] = document
                    scores[identity] = 0.0
                scores[identity] += weight / (self.rank_constant + rank)
        # Python's stable sort preserves first appearance for tied scores.
        ordered = sorted(documents, key=lambda identity: -scores[identity])
        return [deepcopy(documents[identity]) for identity in ordered[:self.k]]

    def invoke(self, value: str) -> list[Document]:
        if not isinstance(value, str):
            raise TypeError("EnsembleRetriever expects a string query")
        results = [retriever.invoke(value) if weight else []
                   for retriever, weight in zip(self.retrievers, self.weights)]
        return self._fuse(results)

    async def ainvoke(self, value: str) -> list[Document]:
        if not isinstance(value, str):
            raise TypeError("EnsembleRetriever expects a string query")

        async def retrieve(retriever, weight):
            return await retriever.ainvoke(value) if weight else []

        results = await _gather_strict([retrieve(retriever, weight)
                                        for retriever, weight in zip(self.retrievers, self.weights)])
        return self._fuse(results)
