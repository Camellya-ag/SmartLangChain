"""In-memory and SQLite caches for embedding providers."""
from abc import ABC, abstractmethod
from collections import OrderedDict
from contextlib import closing
import hashlib
import json
import math
from numbers import Real
from os import PathLike, fspath
from os.path import abspath
import sqlite3
from threading import Lock

from .embeddings import Embeddings


def _vector(value) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("Embedding must be a nonempty list or tuple")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise TypeError("Embedding values must be real numbers")
        try:
            number = float(item)
        except OverflowError as exc:
            raise ValueError("Embedding values must be finite") from exc
        if not math.isfinite(number):
            raise ValueError("Embedding values must be finite")
        result.append(number)
    return tuple(result)


class EmbeddingCache(ABC):
    """Storage for namespaced document and query embeddings."""

    @abstractmethod
    def _get_many(self, keys):
        """Return cached vectors for the provided keys."""

    @abstractmethod
    def _put_many(self, entries):
        """Store a validated batch of vectors."""

    @abstractmethod
    def clear(self):
        """Remove all entries from the cache."""


class InMemoryEmbeddingCache(EmbeddingCache):
    """Thread-safe bounded LRU storage; not persistent and not a security boundary."""

    def __init__(self, max_entries: int = 1024):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self._values: OrderedDict[tuple[str, str, str], tuple[float, ...]] = OrderedDict()
        self._lock = Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()

    def _get_many(self, keys):
        found = {}
        with self._lock:
            for key in keys:
                if key in self._values:
                    self._values.move_to_end(key)
                    found[key] = self._values[key]
        return found

    def _put_many(self, entries):
        with self._lock:
            for key, value in entries.items():
                self._values[key] = value
                self._values.move_to_end(key)
                while len(self._values) > self.max_entries:
                    self._values.popitem(last=False)


class SQLiteEmbeddingCache(EmbeddingCache):
    """File-backed cache with atomic batch writes and separate connections per operation."""

    def __init__(self, path: str | PathLike[str], *, timeout: float = 5.0):
        path = fspath(path)
        if not isinstance(path, str) or not path.strip() or path == ":memory:" or path.startswith("file:"):
            raise ValueError("path must be a nonempty SQLite file path, not an SQLite URI or :memory:")
        if isinstance(timeout, bool) or not isinstance(timeout, Real) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        self.path, self.timeout = abspath(path), float(timeout)
        with closing(self._connect()) as connection, connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS smartlangchain_embedding_cache (
                namespace TEXT NOT NULL,
                kind TEXT NOT NULL,
                digest TEXT NOT NULL,
                vector TEXT NOT NULL,
                PRIMARY KEY (namespace, kind, digest)
            )""")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=self.timeout)

    def __len__(self) -> int:
        with closing(self._connect()) as connection:
            return connection.execute("SELECT COUNT(*) FROM smartlangchain_embedding_cache").fetchone()[0]

    def clear(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM smartlangchain_embedding_cache")

    def _get_many(self, keys):
        found = {}
        with closing(self._connect()) as connection:
            for key in keys:
                row = connection.execute(
                    "SELECT vector FROM smartlangchain_embedding_cache WHERE namespace = ? AND kind = ? AND digest = ?",
                    key).fetchone()
                if row is not None:
                    try:
                        found[key] = _vector(json.loads(row[0]))
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise ValueError("Invalid embedding cache entry") from exc
        return found

    def _put_many(self, entries):
        rows = [(*key, json.dumps(value, allow_nan=False)) for key, value in entries.items()]
        with closing(self._connect()) as connection, connection:
            connection.executemany(
                "INSERT OR REPLACE INTO smartlangchain_embedding_cache (namespace, kind, digest, vector) "
                "VALUES (?, ?, ?, ?)", rows)


class CachedEmbeddings(Embeddings):
    """Cache document and query embeddings separately under a caller-chosen namespace."""

    def __init__(self, embeddings: Embeddings, cache: EmbeddingCache, *, namespace: str):
        if not isinstance(embeddings, Embeddings) or not isinstance(cache, EmbeddingCache):
            raise TypeError("embeddings and cache must be Embeddings and EmbeddingCache")
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a nonempty string")
        self.embeddings, self.cache, self.namespace = embeddings, cache, namespace

    def _key(self, kind: str, text: str) -> tuple[str, str, str]:
        return self.namespace, kind, hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise TypeError("texts must be a list of strings")
        keys = [self._key("document", text) for text in texts]
        unique = dict(zip(keys, texts))
        resolved = self.cache._get_many(unique)
        missing = {key: text for key, text in unique.items() if key not in resolved}
        if missing:
            vectors = self.embeddings.embed_documents(list(missing.values()))
            if not isinstance(vectors, (list, tuple)) or len(vectors) != len(missing):
                raise ValueError("Embedding provider must return one vector per document")
            new_entries = {key: _vector(vector) for key, vector in zip(missing, vectors)}
            combined = {**resolved, **new_entries}
            if len({len(vector) for vector in combined.values()}) > 1:
                raise ValueError("Embedding dimensions do not match")
            self.cache._put_many(new_entries)
            resolved.update(new_entries)
        elif len({len(vector) for vector in resolved.values()}) > 1:
            raise ValueError("Embedding dimensions do not match")
        return [list(resolved[key]) for key in keys]

    def embed_query(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise TypeError("Embedding input must be a string")
        key = self._key("query", text)
        found = self.cache._get_many([key])
        if key in found:
            return list(found[key])
        value = _vector(self.embeddings.embed_query(text))
        self.cache._put_many({key: value})
        return list(value)
