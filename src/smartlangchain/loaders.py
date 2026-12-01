"""Load local text files into Documents with source metadata."""
from abc import ABC, abstractmethod
import csv
import os
from os import PathLike
from pathlib import Path

from .documents import Document


class DocumentLoader(ABC):
    @abstractmethod
    def load(self) -> list[Document]:
        """Load source data into documents, raising on errors."""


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
            documents = []
            for values in reader:
                if not values:
                    continue
                if len(values) != len(headers):
                    raise ValueError(f"CSV record ending on line {reader.line_num} has the wrong number of columns")
                row = dict(zip(headers, values))
                metadata = {"source": str(self.path), "row": len(documents) + 1}
                metadata.update({name: row[name] for name in self.metadata_columns})
                documents.append(Document("\n".join(f"{name}: {row[name]}" for name in columns), metadata))
            return documents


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
        return [document for path in files for document in TextLoader(path, encoding=self.encoding).load()]
