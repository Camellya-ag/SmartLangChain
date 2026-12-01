"""Load local text files into Documents with source metadata."""
from abc import ABC, abstractmethod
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
