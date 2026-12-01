"""Load local text files into Documents with source metadata."""
from abc import ABC, abstractmethod
from collections.abc import Iterator
import csv
import json
import math
import os
from os import PathLike
from pathlib import Path

from .documents import Document


class DocumentLoader(ABC):
    @abstractmethod
    def load(self) -> list[Document]:
        """Load source data into documents, raising on errors."""

    def lazy_load(self) -> Iterator[Document]:
        """Default compatibility path for loaders implementing only load()."""
        yield from self.load()


class TextLoader(DocumentLoader):
    """Read one text file with strict decoding and preserve its line endings."""

    def __init__(self, path: str | PathLike[str], *, encoding: str = "utf-8"):
        self.path = Path(path).resolve()
        self.encoding = encoding

    def load(self) -> list[Document]:
        with self.path.open("r", encoding=self.encoding, errors="strict", newline="") as file:
            return [Document(file.read(), {"source": str(self.path)})]


class CSVLoader(DocumentLoader):
    """Read each CSV record as a document with source and logical row metadata."""

    def __init__(self, path: str | PathLike[str], *, encoding: str = "utf-8-sig", delimiter: str = ",",
                 content_columns: tuple[str, ...] | None = None, metadata_columns: tuple[str, ...] = ()):
        self.path = Path(path).resolve()
        if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in ('\r', '\n', '"'):
            raise ValueError("delimiter must be a single non-quote, non-newline character")
        for name, columns in (("content_columns", content_columns), ("metadata_columns", metadata_columns)):
            if columns is None and name == "content_columns":
                continue
            if (not isinstance(columns, tuple) or (name == "content_columns" and not columns)
                    or any(not isinstance(column, str) or not column for column in columns)
                    or len(set(columns)) != len(columns)):
                raise ValueError(f"{name} must contain unique nonempty column names")
        if set(metadata_columns) & {"source", "row", "start"}:
            raise ValueError("metadata columns must not overwrite source, row or start")
        self.encoding, self.delimiter = encoding, delimiter
        self.content_columns, self.metadata_columns = content_columns, metadata_columns

    def load(self) -> list[Document]:
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        with self.path.open("r", encoding=self.encoding, errors="strict", newline="") as file:
            reader = csv.reader(file, delimiter=self.delimiter, strict=True)
            try:
                headers = next(reader)
            except StopIteration:
                raise ValueError("CSV file must have a header") from None
            if not headers or any(not name.strip() for name in headers) or len(set(headers)) != len(headers):
                raise ValueError("CSV headers must be unique and nonempty")
            columns = self.content_columns if self.content_columns is not None else tuple(headers)
            if not set(columns + self.metadata_columns) <= set(headers):
                raise ValueError("requested CSV column is missing")
            record_number = 0
            for values in reader:
                if not values:
                    continue
                if len(values) != len(headers):
                    raise ValueError(f"CSV record ending on line {reader.line_num} has the wrong number of columns")
                row = dict(zip(headers, values))
                record_number += 1
                metadata = {"source": str(self.path), "row": record_number}
                metadata.update({name: row[name] for name in self.metadata_columns})
                yield Document("\n".join(f"{name}: {row[name]}" for name in columns), metadata)


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite JSON number")
    return result


def _invalid_json_constant(value: str):
    raise ValueError("invalid JSON constant")


class JSONLinesLoader(DocumentLoader):
    """Load one document per JSON object in a JSON Lines file."""

    def __init__(self, path: str | PathLike[str], *, text_key: str = "text",
                 metadata_keys: tuple[str, ...] = (), encoding: str = "utf-8-sig"):
        if not isinstance(text_key, str) or not text_key.strip():
            raise ValueError("text_key must be a nonempty string")
        if (not isinstance(metadata_keys, tuple) or any(not isinstance(key, str) or not key.strip()
                                                        for key in metadata_keys)
                or len(set(metadata_keys)) != len(metadata_keys)):
            raise ValueError("metadata_keys must contain unique nonempty field names")
        if set(metadata_keys) & {"source", "row", "line", "start"}:
            raise ValueError("metadata keys must not overwrite source, row, line or start")
        self.path, self.text_key = Path(path).resolve(), text_key
        self.metadata_keys, self.encoding = metadata_keys, encoding

    def load(self) -> list[Document]:
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        record_number = 0
        with self.path.open("r", encoding=self.encoding, errors="strict") as file:
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line, object_pairs_hook=_unique_json_object,
                                        parse_float=_finite_json_float, parse_constant=_invalid_json_constant)
                except (ValueError, RecursionError):
                    raise ValueError(f"Invalid JSON on line {line_number}") from None
                if not isinstance(record, dict):
                    raise ValueError(f"JSON record on line {line_number} must be an object")
                if self.text_key not in record or not isinstance(record[self.text_key], str):
                    raise ValueError(f"Text field on line {line_number} must be a string")
                record_number += 1
                metadata = {"source": str(self.path), "row": record_number, "line": line_number}
                for key in self.metadata_keys:
                    if key not in record:
                        raise ValueError(f"Metadata field {key!r} is missing on line {line_number}")
                    value = record[key]
                    if value is not None and type(value) not in (str, int, float, bool):
                        raise ValueError(f"Metadata field {key!r} on line {line_number} must be a JSON scalar")
                    metadata[key] = value
                yield Document(record[self.text_key], metadata)


class DirectoryLoader(DocumentLoader):
    """Read selected text extensions from a directory in deterministic order."""

    def __init__(self, path: str | PathLike[str], *, recursive: bool = True,
                 extensions: tuple[str, ...] = (".txt", ".md"), encoding: str = "utf-8"):
        self.path = Path(path).resolve()
        if not isinstance(recursive, bool):
            raise TypeError("recursive must be a bool")
        if not isinstance(extensions, tuple) or not extensions or any(
            not isinstance(ext, str) or not ext.startswith(".") or len(ext) < 2 or
            "/" in ext or "\\" in ext for ext in extensions
        ):
            raise ValueError("extensions must be a nonempty tuple of file extensions")
        self.recursive, self.encoding = recursive, encoding
        self.extensions = frozenset(ext.lower() for ext in extensions)

    def load(self) -> list[Document]:
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        if not self.path.exists():
            raise FileNotFoundError(f"Directory does not exist: {self.path}")
        if not self.path.is_dir():
            raise NotADirectoryError(f"Not a directory: {self.path}")
        files = []

        def raise_walk_error(error: OSError) -> None:
            raise error

        for root, dirs, names in os.walk(self.path, followlinks=False, onerror=raise_walk_error):
            dirs[:] = sorted(directory for directory in dirs if not (Path(root) / directory).is_symlink())
            if not self.recursive:
                dirs.clear()
            for name in sorted(names):
                path = Path(root) / name
                if not path.is_symlink() and path.suffix.lower() in self.extensions and path.is_file():
                    files.append(path)
        for path in files:
            yield from TextLoader(path, encoding=self.encoding).load()
