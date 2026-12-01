"""Shared metadata filtering for in-memory retrievers."""
from collections.abc import Mapping
import math

from .documents import Document


def _scalar(value: object) -> None:
    if value is not None and type(value) not in (str, int, float, bool):
        raise TypeError("filter values must be JSON scalars")
    if type(value) is float and not math.isfinite(value):
        raise ValueError("filter floats must be finite")


def validate_where(where: Mapping[str, object] | None) -> dict[str, object]:
    if where is None:
        return {}
    if not isinstance(where, Mapping):
        raise TypeError("where must be a mapping")
    result = {}
    for key, value in where.items():
        if not isinstance(key, str) or not key:
            raise ValueError("filter keys must be nonempty strings")
        if isinstance(value, Mapping):
            if not value:
                raise ValueError("filter operator mapping must not be empty")
            operators = {}
            for operator, operand in value.items():
                if operator == "$in":
                    if not isinstance(operand, list) or not operand:
                        raise ValueError("$in requires a nonempty list of JSON scalars")
                    for item in operand:
                        _scalar(item)
                    operators[operator] = list(operand)
                elif operator == "$ne":
                    _scalar(operand)
                    operators[operator] = operand
                elif operator in ("$gt", "$gte", "$lt", "$lte"):
                    _scalar(operand)
                    if type(operand) not in (int, float):
                        raise TypeError("range filter values must be numbers")
                    operators[operator] = operand
                else:
                    raise ValueError("unknown metadata filter operator")
            result[key] = operators
        else:
            _scalar(value)
            result[key] = value
    return result


def _equal(left: object, right: object) -> bool:
    return type(left) is type(right) and left == right


def _matches(value: object, condition: object) -> bool:
    if not isinstance(condition, Mapping):
        return _equal(value, condition)
    for operator, operand in condition.items():
        if operator == "$in":
            if not any(_equal(value, candidate) for candidate in operand):
                return False
        elif operator == "$ne":
            if _equal(value, operand):
                return False
        else:
            if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
                return False
            if operator == "$gt" and not value > operand:
                return False
            if operator == "$gte" and not value >= operand:
                return False
            if operator == "$lt" and not value < operand:
                return False
            if operator == "$lte" and not value <= operand:
                return False
    return True


def matches_metadata(document: Document, where: Mapping[str, object]) -> bool:
    if not where:
        return True
    if not isinstance(document.metadata, dict):
        return False
    return all(key in document.metadata and _matches(document.metadata[key], value)
               for key, value in where.items())
