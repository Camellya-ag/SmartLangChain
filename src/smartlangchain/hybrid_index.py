"""Coordinated in-memory updates for lexical and vector retrieval."""
from collections.abc import Mapping
from copy import copy, deepcopy

from .core import Runnable
from .documents import Document
from .embeddings import Embeddings
from .retrievers import BM25Retriever, EnsembleRetriever
from .vectorstores import InMemoryVectorStore


class InMemoryHybridIndex(Runnable):
    """Own a BM25 index and a vector index with staged source updates."""

    def __init__(self, documents: list[Document], embeddings: Embeddings, *, k: int = 4,
                 candidate_k: int = 10, weights: list[float] | None = None,
                 min_score: float | None = None, where: Mapping[str, object] | None = None):
        documents = deepcopy(documents)
        lexical = BM25Retriever(documents, k=candidate_k, where=where)
        store = InMemoryVectorStore(embeddings)
        store.add_documents(documents)
        vector = store.as_retriever(k=candidate_k, min_score=min_score, where=where)
        ensemble = EnsembleRetriever([lexical, vector], k=k, weights=weights)
        self._state = (lexical, store, vector, ensemble)

    @staticmethod
    def _staged(state):
        lexical, store, vector, ensemble = state
        next_lexical = copy(lexical)
        next_store = copy(store)
        next_vector = copy(vector)
        next_vector.store = next_store
        next_ensemble = copy(ensemble)
        next_ensemble.retrievers = (next_lexical, next_vector)
        return next_lexical, next_store, next_vector, next_ensemble

    def replace_sources(self, replacements: Mapping[str, list[Document]]) -> dict[str, int]:
        """Commit new sources only after both staged indexes have been prepared."""
        if not isinstance(replacements, Mapping):
            raise TypeError("replacements must be a mapping of sources to document lists")
        replacements = deepcopy(dict(replacements))
        staged = self._staged(self._state)
        lexical, store, _, _ = staged
        lexical_counts = lexical.replace_sources(replacements)
        vector_counts = store.replace_sources(replacements)
        if lexical_counts != vector_counts:
            raise RuntimeError("hybrid indexes have inconsistent source counts")
        self._state = staged
        return lexical_counts

    def delete_sources(self, sources: list[str]) -> int:
        """Delete sources from both staged indexes before switching the view."""
        staged = self._staged(self._state)
        lexical, store, _, _ = staged
        lexical_count = lexical.delete_sources(sources)
        vector_count = store.delete_sources(sources)
        if lexical_count != vector_count:
            raise RuntimeError("hybrid indexes have inconsistent source counts")
        self._state = staged
        return lexical_count

    def invoke(self, value: str) -> list[Document]:
        return self._state[3].invoke(value)

    async def ainvoke(self, value: str) -> list[Document]:
        ensemble = self._state[3]
        return await ensemble.ainvoke(value)
