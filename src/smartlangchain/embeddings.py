"""Interfaces for converting text to numeric vectors."""
from abc import ABC, abstractmethod
import hashlib
import json
import math
import re
import urllib.error
import urllib.request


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


class OpenAICompatibleEmbeddings(Embeddings):
    """Call an embeddings endpoint returning indexed floating-point vectors."""

    def __init__(self, model: str, api_key: str, base_url: str, *, timeout: float = 30,
                 batch_size: int = 64):
        if not all(isinstance(value, str) and value.strip() for value in (model, api_key, base_url)):
            raise ValueError("model, api_key and base_url must be nonempty strings")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.model, self.api_key = model, api_key
        self.url = base_url.rstrip("/") + "/embeddings"
        self.timeout, self.batch_size = timeout, batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise TypeError("texts must be a list of strings")
        if any(not text for text in texts):
            raise ValueError("Embedding inputs must not be empty strings")
        if not texts:
            return []
        vectors: list[list[float]] = []
        dimensions = None
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            data = json.dumps({"model": self.model, "input": batch, "encoding_format": "float"}).encode("utf-8")
            request = urllib.request.Request(self.url, data=data, headers={
                "Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
            except urllib.error.HTTPError as exc:
                exc.close()
                raise RuntimeError(f"Embedding API returned HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                raise RuntimeError("Could not reach embedding API") from exc
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Invalid embedding API response") from exc
            try:
                items = result["data"]
                if not isinstance(items, list) or len(items) != len(batch):
                    raise ValueError
                ordered = [None] * len(batch)
                for item in items:
                    index = item["index"]
                    vector = item["embedding"]
                    if type(index) is not int or not 0 <= index < len(batch) or ordered[index] is not None:
                        raise ValueError
                    if not isinstance(vector, list) or not vector:
                        raise ValueError
                    if dimensions is None:
                        dimensions = len(vector)
                    if len(vector) != dimensions:
                        raise ValueError
                    if any(type(number) not in (int, float) or not math.isfinite(number) for number in vector):
                        raise ValueError
                    ordered[index] = [float(number) for number in vector]
                vectors.extend(ordered)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Invalid embedding API response") from exc
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
