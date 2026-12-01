"""Select few-shot examples using an in-memory vector index."""
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from .core import Runnable
from .documents import Document
from .embeddings import Embeddings
from .vectorstores import InMemoryVectorStore


class SimilarityExampleSelector(Runnable):
    """Select example snapshots by cosine similarity of specified string fields."""

    def __init__(self, embeddings: Embeddings, examples: list[Mapping[str, Any]], *,
                 input_keys: tuple[str, ...], k: int = 4, min_score: float | None = None):
        if (not isinstance(input_keys, tuple) or not input_keys
                or any(not isinstance(key, str) or not key.strip() for key in input_keys)
                or len(set(input_keys)) != len(input_keys)):
            raise ValueError("input_keys must be a nonempty tuple of unique nonempty strings")
        self.input_keys = input_keys
        self._store = InMemoryVectorStore(embeddings)
        self._retriever = self._store.as_retriever(k=k, min_score=min_score)
        self._examples: list[dict[str, Any]] = []
        self.add_examples(examples)

    def _text(self, value: Mapping[str, Any]) -> str:
        if not isinstance(value, Mapping):
            raise TypeError("example and input must be mappings")
        parts = [value[key] for key in self.input_keys]
        if not all(isinstance(part, str) for part in parts):
            raise TypeError("selected fields must be strings")
        text = "\n".join(parts)
        if not text.strip():
            raise ValueError("selected fields must not all be empty")
        return text

    def add_examples(self, examples: list[Mapping[str, Any]]) -> None:
        """Append a batch only after all examples and embeddings are valid."""
        if not isinstance(examples, list) or not all(isinstance(item, Mapping) for item in examples):
            raise TypeError("examples must be a list of mappings")
        snapshots = [deepcopy(dict(example)) for example in examples]
        start = len(self._examples)
        documents = [Document(self._text(example), {"example_index": start + index})
                     for index, example in enumerate(snapshots)]
        self._store.add_documents(documents)
        self._examples.extend(snapshots)

    def invoke(self, value: Mapping[str, Any]) -> list[dict[str, Any]]:
        documents = self._retriever.invoke(self._text(value))
        return [deepcopy(self._examples[document.metadata["example_index"]]) for document in documents]


class MMRExampleSelector(SimilarityExampleSelector):
    """Select relevant examples while favoring diversity among the results."""

    def __init__(self, embeddings: Embeddings, examples: list[Mapping[str, Any]], *,
                 input_keys: tuple[str, ...], k: int = 4, fetch_k: int = 20,
                 lambda_mult: float = 0.5, min_score: float | None = None):
        super().__init__(embeddings, [], input_keys=input_keys, k=k, min_score=min_score)
        self._retriever = self._store.as_mmr_retriever(
            k=k, fetch_k=fetch_k, lambda_mult=lambda_mult, min_score=min_score)
        self.add_examples(examples)
