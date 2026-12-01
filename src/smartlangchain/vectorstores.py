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


def _validate_where(where: Mapping[str, object] | None) -> dict[str, object]:
    if where is None:
        return {}
    if not isinstance(where, Mapping):
        raise TypeError("where must be a mapping")
    result = dict(where)
    for key, value in result.items():
        if not isinstance(key, str) or not key:
            raise ValueError("filter keys must be nonempty strings")
        if value is not None and type(value) not in (str, int, float, bool):
            raise TypeError("filter values must be JSON scalars")
        if type(value) is float and not math.isfinite(value):
            raise ValueError("filter floats must be finite")
    return result


def _matches_metadata(document: Document, where: Mapping[str, object]) -> bool:
    if not where:
        return True
    if not isinstance(document.metadata, dict):
        return False
    return all(key in document.metadata and type(document.metadata[key]) is type(value)
               and document.metadata[key] == value for key, value in where.items())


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

    def _prepare_documents(self, documents: list[Document], *, source: str | None = None):
        if not isinstance(documents, list) or not all(isinstance(doc, Document) for doc in documents):
            raise TypeError("documents must be a list of Document objects")
        if not documents:
            return [], self._dimensions
        snapshots = deepcopy(documents)
        if any(not isinstance(doc.text, str) for doc in snapshots):
            raise TypeError("Document text must be a string")
        if source is not None and any(not isinstance(doc.metadata, dict) or doc.metadata.get("source") != source
                                      for doc in snapshots):
            raise ValueError("every document must have metadata source matching the requested source")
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
        if not isinstance(documents, list) or not documents:
            raise ValueError("documents must be a nonempty list; use delete_sources to remove a source")
        pending, dimensions = self._prepare_documents(documents, source=source)
        entries = []
        removed = 0
        for document, vector in self._entries:
            document_source = document.metadata.get("source") if isinstance(document.metadata, dict) else None
            if isinstance(document_source, str) and document_source == source:
                if removed == 0:
                    entries.extend(pending)
                removed += 1
            else:
                entries.append((document, vector))
        if removed == 0:
            entries.extend(pending)
        self._entries, self._dimensions = entries, dimensions
        return removed

    def similarity_search_with_score(self, query: str, *, k: int = 4, min_score: float | None = None,
                                     where: Mapping[str, object] | None = None) -> list[tuple[Document, float]]:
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
            score = max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(query_vector, vector))))
            if min_score is None or score >= min_score:
                ranked.append((score, index, document))
        ranked.sort(key=lambda entry: (-entry[0], entry[1]))
        return [(deepcopy(document), score) for score, _, document in ranked[:k]]

    def as_retriever(self, *, k: int = 4, min_score: float | None = None,
                     where: Mapping[str, object] | None = None) -> "VectorStoreRetriever":
        return VectorStoreRetriever(self, k=k, min_score=min_score, where=where)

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
