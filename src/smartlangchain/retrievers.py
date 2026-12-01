"""Lexical and rank-fusion retrievers."""
import math
import re
from itertools import zip_longest
from collections import Counter
from collections.abc import Callable, Hashable, Mapping
from copy import deepcopy
from numbers import Real
from typing import Any
from .core import Runnable, _gather_strict, as_runnable
from .documents import Document
from ._metadata import matches_metadata, validate_where


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
    return words


class InMemoryRetriever(Runnable):
    """Offline lexical search over snapshots of the supplied documents."""

    def __init__(self, documents: list[Document], k: int = 4, *, where: Mapping[str, object] | None = None):
        self.k = k
        self._where = validate_where(where)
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
        """Return a snapshot of indexed documents."""
        return deepcopy(self._documents)

    @property
    def vectors(self) -> list[Counter]:
        return deepcopy(self._vectors)

    def add_documents(self, documents: list[Document]) -> None:
        """Index a batch only after all inputs have been validated and copied."""
        snapshots, vectors = self._prepare_documents(documents)
        self._documents.extend(snapshots)
        self._vectors.extend(vectors)

    @staticmethod
    def _prepare_documents(documents: list[Document]) -> tuple[list[Document], list[Counter]]:
        if not isinstance(documents, list) or not all(isinstance(document, Document) for document in documents):
            raise TypeError("documents must be a list of Document objects")
        snapshots = deepcopy(documents)
        if not all(isinstance(document.text, str) for document in snapshots):
            raise TypeError("Document text must be a string")
        vectors = [Counter(_tokens(document.text)) for document in snapshots]
        return snapshots, vectors

    def replace_source(self, source: str, documents: list[Document]) -> int:
        """Replace one source after validating and indexing its complete new batch."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a nonempty string")
        return self.replace_sources({source: documents})[source]

    def replace_sources(self, replacements: Mapping[str, list[Document]]) -> dict[str, int]:
        """Prepare every replacement before modifying this retriever's index."""
        if not isinstance(replacements, Mapping):
            raise TypeError("replacements must be a mapping of sources to document lists")
        batches = {}
        for source, documents in replacements.items():
            if not isinstance(source, str) or not source.strip():
                raise ValueError("source must be a nonempty string")
            if not isinstance(documents, list) or not documents:
                raise ValueError("documents must be a nonempty list; use delete_sources to remove a source")
            snapshots, vectors = self._prepare_documents(documents)
            if any(not isinstance(doc.metadata, dict) or doc.metadata.get("source") != source for doc in snapshots):
                raise ValueError("every document must have metadata source matching the requested source")
            batches[source] = list(zip(snapshots, vectors))
        entries = []
        removed = {source: 0 for source in batches}
        for document, vector in zip(self._documents, self._vectors):
            document_source = document.metadata.get("source") if isinstance(document.metadata, dict) else None
            if isinstance(document_source, str) and document_source in batches:
                if removed[document_source] == 0:
                    entries.extend(batches[document_source])
                removed[document_source] += 1
            else:
                entries.append((document, vector))
        for source in batches:
            if removed[source] == 0:
                entries.extend(batches[source])
        self._documents = [document for document, _ in entries]
        self._vectors = [vector for _, vector in entries]
        return removed

    def delete_sources(self, sources: list[str]) -> int:
        """Remove indexed chunks from the given sources and return their count."""
        if not isinstance(sources, list) or not all(isinstance(source, str) and source.strip() for source in sources):
            raise ValueError("sources must be a list of nonempty strings")
        wanted = set(sources)
        kept = []
        for document, vector in zip(self._documents, self._vectors):
            source = document.metadata.get("source") if isinstance(document.metadata, dict) else None
            if not isinstance(source, str) or source not in wanted:
                kept.append((document, vector))
        removed = len(self._documents) - len(kept)
        self._documents = [document for document, _ in kept]
        self._vectors = [vector for _, vector in kept]
        return removed

    def invoke(self, value: str) -> list[Document]:
        if not isinstance(value, str):
            raise TypeError("InMemoryRetriever expects a string query")
        query = Counter(_tokens(value))
        query_norm = math.sqrt(sum(n * n for n in query.values()))
        if not query_norm:
            return []
        ranked = []
        for index, vector in enumerate(self._vectors):
            if not matches_metadata(self._documents[index], self._where):
                continue
            norm = math.sqrt(sum(n * n for n in vector.values()))
            score = sum(n * vector.get(term, 0) for term, n in query.items()) / (query_norm * norm) if norm else 0
            if score > 0:
                ranked.append((score, index))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [deepcopy(self._documents[index]) for _, index in ranked[:self.k]]


class BM25Retriever(InMemoryRetriever):
    """Small in-memory BM25 Okapi retriever using the built-in lexical tokenizer."""

    def __init__(self, documents: list[Document], k: int = 4, *, k1: float = 1.5, b: float = 0.75,
                 where: Mapping[str, object] | None = None):
        for name, value in (("k1", k1), ("b", b)):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite number")
            try:
                number = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name} must be a finite number") from exc
            if not math.isfinite(number) or (name == "k1" and number <= 0) or (name == "b" and not 0 <= number <= 1):
                raise ValueError(f"invalid {name}")
            setattr(self, name, number)
        super().__init__(documents, k, where=where)

    def invoke(self, value: str) -> list[Document]:
        if not isinstance(value, str):
            raise TypeError("BM25Retriever expects a string query")
        terms = set(_tokens(value))
        if not terms:
            return []
        candidates = [(index, vector) for index, vector in enumerate(self._vectors)
                      if matches_metadata(self._documents[index], self._where)]
        if not candidates:
            return []
        lengths = [sum(vector.values()) for _, vector in candidates]
        average_length = sum(lengths) / len(lengths)
        if not average_length:
            return []
        count = len(candidates)
        frequencies = Counter(term for _, vector in candidates for term in vector if term in terms)
        idf = {term: math.log1p((count - frequency + 0.5) / (frequency + 0.5))
               for term, frequency in frequencies.items()}
        ranked = []
        for (index, vector), length in zip(candidates, lengths):
            norm = 1 - self.b + self.b * length / average_length
            score = 0.0
            for term, term_idf in idf.items():
                frequency = vector.get(term, 0)
                if frequency:
                    if self.k1 >= 1:
                        saturation = frequency * (1 + 1 / self.k1) / (frequency / self.k1 + norm)
                    else:
                        saturation = frequency * (1 + self.k1) / (frequency + self.k1 * norm)
                    score += term_idf * saturation
            if score > 0:
                ranked.append((score, index))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [deepcopy(self._documents[index]) for _, index in ranked[:self.k]]


def _default_document_key(document: Document) -> Hashable:
    """Group identical text from the same source, record and character offset."""
    if not isinstance(document.metadata, dict):
        raise TypeError("Document metadata must be a dict")
    source, row, start = (document.metadata.get("source"), document.metadata.get("row"),
                          document.metadata.get("start"))
    return (document.text, source if isinstance(source, str) else None,
            row if type(row) is int else None, start if type(start) is int else None)


class RerankingRetriever(Runnable):
    """Score retrieved documents against the query and return the highest-scoring ones."""

    def __init__(self, retriever: Runnable | Callable, scorer: Runnable | Callable, *, k: int = 4,
                 min_score: float | None = None, max_concurrency: int = 5):
        for name, value in (("k", k), ("max_concurrency", max_concurrency)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.min_score = self._score(min_score) if min_score is not None else None
        self.retriever, self.scorer = as_runnable(retriever), as_runnable(scorer)
        self.k, self.max_concurrency = k, max_concurrency

    @staticmethod
    def _score(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("score must be a finite real number")
        try:
            result = float(value)
        except OverflowError as exc:
            raise ValueError("score must be a finite real number") from exc
        if not math.isfinite(result):
            raise ValueError("score must be a finite real number")
        return result

    @staticmethod
    def _question(value: str) -> str:
        if not isinstance(value, str):
            raise TypeError("RerankingRetriever expects a string query")
        if not value.strip():
            raise ValueError("query must not be blank")
        return value

    @staticmethod
    def _documents(value: Any) -> list[Document]:
        if not isinstance(value, list) or not all(isinstance(doc, Document) and isinstance(doc.text, str) for doc in value):
            raise TypeError("retriever must return a list of Documents with string text")
        return deepcopy(value)

    def _rank(self, documents: list[Document], scores: list[Any]) -> list[tuple[Document, float]]:
        if len(scores) != len(documents):
            raise ValueError("scorer must return one score per document")
        ranked = [(self._score(score), index) for index, score in enumerate(scores)]
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [(documents[index], score) for score, index in ranked
                if self.min_score is None or score >= self.min_score][:self.k]

    def invoke(self, value: str) -> list[Document]:
        return [document for document, _ in self.invoke_with_scores(value)]

    def invoke_with_scores(self, value: str) -> list[tuple[Document, float]]:
        """Return ranked document snapshots and their scores from one scoring pass."""
        question = self._question(value)
        documents = self._documents(self.retriever.invoke(question))
        if not documents:
            return []
        inputs = [{"query": question, "document": deepcopy(document)} for document in documents]
        return self._rank(documents, self.scorer.batch(inputs))

    async def ainvoke(self, value: str) -> list[Document]:
        return [document for document, _ in await self.ainvoke_with_scores(value)]

    async def ainvoke_with_scores(self, value: str) -> list[tuple[Document, float]]:
        """Return scored documents using the async retriever and scorer."""
        question = self._question(value)
        documents = self._documents(await self.retriever.ainvoke(question))
        if not documents:
            return []
        inputs = [{"query": question, "document": deepcopy(document)} for document in documents]
        scores = await self.scorer.abatch(inputs, max_concurrency=self.max_concurrency)
        return self._rank(documents, scores)


class MultiQueryRetriever(Runnable):
    """Expand a question into queries and interleave deduplicated results."""

    def __init__(self, retriever: Runnable | Callable, query_generator: Runnable | Callable, *,
                 k: int = 4, max_queries: int = 4, include_original: bool = True,
                 key: Callable[[Document], Hashable] | None = None):
        for name, value in (("k", k), ("max_queries", max_queries)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(include_original, bool):
            raise TypeError("include_original must be a bool")
        if key is not None and not callable(key):
            raise TypeError("key must be callable")
        self.retriever, self.query_generator = as_runnable(retriever), as_runnable(query_generator)
        self.k, self.max_queries, self.include_original = k, max_queries, include_original
        self.key = _default_document_key if key is None else key

    @staticmethod
    def _question(value: str) -> str:
        if not isinstance(value, str):
            raise TypeError("MultiQueryRetriever expects a string query")
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()

    def _queries(self, question: str, generated: Any) -> list[str]:
        if not isinstance(generated, list) or not all(isinstance(query, str) and query.strip() for query in generated):
            raise TypeError("query_generator must return a list of nonblank strings")
        queries = [question] if self.include_original else []
        seen = set(queries)
        for query in generated:
            query = query.strip()
            if query not in seen:
                queries.append(query)
                seen.add(query)
        return queries[:self.max_queries]

    def _merge(self, results: list[list[Document]]) -> list[Document]:
        if not all(isinstance(result, list) and all(isinstance(doc, Document) and isinstance(doc.text, str)
                                                      for doc in result) for result in results):
            raise TypeError("retriever must return a list of Documents with string text")
        seen = set()
        selected = []
        for group in zip_longest(*results):
            for document in group:
                if document is None:
                    continue
                identity = self.key(document)
                try:
                    hash(identity)
                except TypeError as exc:
                    raise TypeError("document key must be hashable") from exc
                if identity not in seen:
                    seen.add(identity)
                    selected.append(deepcopy(document))
                    if len(selected) == self.k:
                        return selected
        return selected

    def invoke(self, value: str) -> list[Document]:
        question = self._question(value)
        queries = self._queries(question, self.query_generator.invoke(question))
        return self._merge([self.retriever.invoke(query) for query in queries])

    async def ainvoke(self, value: str) -> list[Document]:
        question = self._question(value)
        queries = self._queries(question, await self.query_generator.ainvoke(question))
        results = await _gather_strict([self.retriever.ainvoke(query) for query in queries])
        return self._merge(results)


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
