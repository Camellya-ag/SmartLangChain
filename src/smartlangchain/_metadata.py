"""Shared exact-match metadata filtering for in-memory retrievers."""
from collections.abc import Mapping
import math

from .documents import Document


def validate_where(where: Mapping[str, object] | None) -> dict[str, object]:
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


def matches_metadata(document: Document, where: Mapping[str, object]) -> bool:
    if not where:
        return True
    if not isinstance(document.metadata, dict):
        return False
    return all(key in document.metadata and type(document.metadata[key]) is type(value)
               and document.metadata[key] == value for key, value in where.items())
