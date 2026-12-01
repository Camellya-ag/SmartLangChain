"""A small, explicit in-memory vector index with cosine similarity."""
from collections.abc import Mapping, Sequence
from copy import deepcopy
import json
import math
from numbers import Real
import os
from pathlib import Path
import tempfile

from .core import Runnable
from .documents import Document
from .embeddings import Embeddings
from ._metadata import matches_metadata as _matches_metadata, validate_where as _validate_where


def _embedding_id(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("embedding_id must be a nonempty string")


def _validate_json_value(value, active: set[int] | None = None) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if math.isfinite(value):
            return
        raise ValueError("Metadata floats must be finite")
    if type(value) not in (list, dict):
        raise TypeError("Metadata must contain only JSON values")
    if active is None:
        active = set()
    if id(value) in active:
        raise ValueError("Metadata must not contain cycles")
    active.add(id(value))
    try:
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError("Metadata keys must be strings")
            children = value.values()
        else:
            children = value
        for child in children:
            _validate_json_value(child, active)
    finally:
        active.remove(id(value))


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in vector index")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Non-finite number in vector index")


def _validate_search_options(k: int, min_score: float | None) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    if min_score is not None and (isinstance(min_score, bool) or not isinstance(min_score, Real)
                                  or not -1 <= min_score <= 1):
        raise ValueError("min_score must be between -1 and 1")


def _validate_mmr_options(k: int, fetch_k: int, lambda_mult: float) -> None:
    if isinstance(fetch_k, bool) or not isinstance(fetch_k, int) or fetch_k < k:
        raise ValueError("fetch_k must be an integer greater than or equal to k")
    if (isinstance(lambda_mult, bool) or not isinstance(lambda_mult, Real)
            or not 0 <= lambda_mult <= 1):
        raise ValueError("lambda_mult must be between 0 and 1")


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(left, right))))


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

    def _prepare_documents(self, documents: list[Document]):
        if not isinstance(documents, list) or not all(isinstance(doc, Document) for doc in documents):
            raise TypeError("documents must be a list of Document objects")
        if not documents:
            return [], self._dimensions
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
        return pending, dimensions

    def add_documents(self, documents: list[Document]) -> None:
        pending, dimensions = self._prepare_documents(documents)
        self._entries.extend(pending)
        self._dimensions = dimensions

    def replace_source(self, source: str, documents: list[Document]) -> int:
        """Prepare new chunks before replacing all chunks of one source in memory."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a nonempty string")
        return self.replace_sources({source: documents})[source]

    def replace_sources(self, replacements: Mapping[str, list[Document]]) -> dict[str, int]:
        """Replace multiple sources after all new chunks have been embedded successfully."""
        if not isinstance(replacements, Mapping):
            raise TypeError("replacements must be a mapping of sources to document lists")
        batches = {}
        flattened = []
        for source, documents in replacements.items():
            if not isinstance(source, str) or not source.strip():
                raise ValueError("source must be a nonempty string")
            if not isinstance(documents, list) or not documents:
                raise ValueError("documents must be a nonempty list; use delete_sources to remove a source")
            if not all(isinstance(doc, Document) for doc in documents):
                raise TypeError("documents must be a list of Document objects")
            if any(not isinstance(doc.metadata, dict) or doc.metadata.get("source") != source for doc in documents):
                raise ValueError("every document must have metadata source matching the requested source")
            batches[source] = len(documents)
            flattened.extend(documents)
        pending, dimensions = self._prepare_documents(flattened)
        by_source = {}
        offset = 0
        for source, count in batches.items():
            by_source[source] = pending[offset:offset + count]
            offset += count
        entries = []
        removed = {source: 0 for source in batches}
        for document, vector in self._entries:
            document_source = document.metadata.get("source") if isinstance(document.metadata, dict) else None
            if isinstance(document_source, str) and document_source in by_source:
                if removed[document_source] == 0:
                    entries.extend(by_source[document_source])
                removed[document_source] += 1
            else:
                entries.append((document, vector))
        for source in batches:
            if removed[source] == 0:
                entries.extend(by_source[source])
        self._entries, self._dimensions = entries, dimensions
        return removed

    def similarity_search_with_score(self, query: str, *, k: int = 4, min_score: float | None = None,
                                     where: Mapping[str, object] | None = None) -> list[tuple[Document, float]]:
        ranked = self._ranked_candidates(query, k, min_score, where)
        return [(deepcopy(document), score) for score, _, document, _ in ranked[:k]]

    def _ranked_candidates(self, query: str, k: int, min_score: float | None,
                           where: Mapping[str, object] | None):
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        _validate_search_options(k, min_score)
        filters = _validate_where(where)
        candidates = [(index, document, vector) for index, (document, vector) in enumerate(self._entries)
                      if _matches_metadata(document, filters)]
        if not candidates:
            return []
        query_vector = _normalized(self.embeddings.embed_query(query), self._dimensions)
        ranked = []
        for index, document, vector in candidates:
            score = _cosine(query_vector, vector)
            if min_score is None or score >= min_score:
                ranked.append((score, index, document, vector))
        ranked.sort(key=lambda entry: (-entry[0], entry[1]))
        return ranked

    def max_marginal_relevance_search(self, query: str, *, k: int = 4, fetch_k: int = 20,
                                      lambda_mult: float = 0.5, min_score: float | None = None,
                                      where: Mapping[str, object] | None = None) -> list[Document]:
        """Select relevant candidates while penalizing similarity to selected documents."""
        _validate_search_options(k, min_score)
        _validate_mmr_options(k, fetch_k, lambda_mult)
        candidates = self._ranked_candidates(query, k, min_score, where)[:fetch_k]
        if not candidates:
            return []
        selected = [candidates.pop(0)]
        while candidates and len(selected) < k:
            best = max(range(len(candidates)), key=lambda index: (
                lambda_mult * candidates[index][0]
                - (1 - lambda_mult) * max(_cosine(candidates[index][3], item[3]) for item in selected)))
            selected.append(candidates.pop(best))
        return [deepcopy(item[2]) for item in selected]

    def as_retriever(self, *, k: int = 4, min_score: float | None = None,
                     where: Mapping[str, object] | None = None) -> "VectorStoreRetriever":
        return VectorStoreRetriever(self, k=k, min_score=min_score, where=where)

    def as_mmr_retriever(self, *, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5,
                         min_score: float | None = None,
                         where: Mapping[str, object] | None = None) -> "MMRVectorStoreRetriever":
        return MMRVectorStoreRetriever(self, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult,
                                       min_score=min_score, where=where)

    def delete_sources(self, sources: list[str]) -> int:
        """Remove all indexed chunks whose source matches; return the number removed."""
        if not isinstance(sources, list) or not all(isinstance(source, str) and source.strip() for source in sources):
            raise ValueError("sources must be a list of nonempty strings")
        wanted = set(sources)
        kept = []
        for document, vector in self._entries:
            source = document.metadata.get("source") if isinstance(document.metadata, dict) else None
            if not isinstance(source, str) or source not in wanted:
                kept.append((document, vector))
        removed = len(self._entries) - len(kept)
        self._entries = kept
        if not kept:
            self._dimensions = None
        return removed

    def save_local(self, path: str | os.PathLike[str], *, embedding_id: str) -> None:
        """Atomically replace a JSON snapshot; embedding_id is supplied by the caller."""
        _embedding_id(embedding_id)
        entries = []
        for document, vector in self._entries:
            if not isinstance(document.metadata, dict):
                raise TypeError("Document metadata must be a JSON object")
            _validate_json_value(document.metadata)
            entries.append({"text": document.text, "metadata": document.metadata, "vector": vector})
        payload = {"version": 1, "embedding_id": embedding_id, "dimensions": self._dimensions, "entries": entries}
        serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        destination = Path(path).absolute()
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                             prefix=".smartlangchain-", suffix=".tmp", delete=False) as file:
                temp_path = Path(file.name)
                file.write(serialized)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, destination)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @classmethod
    def load_local(cls, path: str | os.PathLike[str], embeddings: Embeddings, *, embedding_id: str) -> "InMemoryVectorStore":
        """Load and validate a snapshot without embedding the stored documents again."""
        _embedding_id(embedding_id)
        store = cls(embeddings)
        with Path(path).open("r", encoding="utf-8") as file:
            payload = json.load(file, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
        if not isinstance(payload, dict) or set(payload) != {"version", "embedding_id", "dimensions", "entries"}:
            raise ValueError("Invalid vector index format")
        if type(payload["version"]) is not int or payload["version"] != 1:
            raise ValueError("Unsupported vector index version")
        if payload["embedding_id"] != embedding_id:
            raise ValueError("Vector index embedding_id does not match")
        dimensions, entries = payload["dimensions"], payload["entries"]
        if not isinstance(entries, list) or (entries and (type(dimensions) is not int or dimensions <= 0)):
            raise ValueError("Invalid vector index dimensions or entries")
        if not entries and dimensions is not None:
            raise ValueError("Empty vector index must have no dimensions")
        pending = []
        for entry in entries:
            if (not isinstance(entry, dict) or set(entry) != {"text", "metadata", "vector"}
                    or not isinstance(entry["text"], str) or not isinstance(entry["metadata"], dict)):
                raise ValueError("Invalid vector index entry")
            _validate_json_value(entry["metadata"])
            pending.append((Document(entry["text"], entry["metadata"]), _normalized(entry["vector"], dimensions)))
        store._dimensions, store._entries = dimensions, pending
        return store


class VectorStoreRetriever(Runnable):
    def __init__(self, store: InMemoryVectorStore, *, k: int = 4, min_score: float | None = None,
                 where: Mapping[str, object] | None = None):
        if not isinstance(store, InMemoryVectorStore):
            raise TypeError("store must be an InMemoryVectorStore")
        _validate_search_options(k, min_score)
        self.store, self.k, self.min_score = store, k, min_score
        self._where = _validate_where(where)

    def invoke(self, value: str) -> list[Document]:
        return [doc for doc, _ in self.store.similarity_search_with_score(
            value, k=self.k, min_score=self.min_score, where=self._where)]


class MMRVectorStoreRetriever(VectorStoreRetriever):
    def __init__(self, store: InMemoryVectorStore, *, k: int = 4, fetch_k: int = 20,
                 lambda_mult: float = 0.5, min_score: float | None = None,
                 where: Mapping[str, object] | None = None):
        super().__init__(store, k=k, min_score=min_score, where=where)
        _validate_mmr_options(k, fetch_k, lambda_mult)
        self.fetch_k, self.lambda_mult = fetch_k, lambda_mult

    def invoke(self, value: str) -> list[Document]:
        return self.store.max_marginal_relevance_search(
            value, k=self.k, fetch_k=self.fetch_k, lambda_mult=self.lambda_mult,
            min_score=self.min_score, where=self._where)
