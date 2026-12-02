"""Document loading (Task 3) with LangChain loaders: TextLoader, PyPDFLoader (and CSVLoader).

Two entry points:
  * load_documents()     -> the sample documents in data/ (used by the command-line tasks)
  * load_uploaded(files) -> files uploaded in the Streamlit UI (loaded dynamically)
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from app import config
from app.logger import get_logger

logger = get_logger(__name__)

FOLDER_SUFFIXES = {".txt", ".pdf"}          # scanned in data/
UPLOAD_SUFFIXES = {".txt", ".pdf", ".csv"}  # accepted from the UI


class DocumentLoadError(RuntimeError):
    """Raised when no usable documents can be loaded."""


def _load_text_file(path: Path) -> list[Document]:
    try:
        return TextLoader(str(path), encoding="utf-8").load()
    except (RuntimeError, UnicodeDecodeError):
        logger.warning("%s is not valid UTF-8; retrying with latin-1", path.name)
        return TextLoader(str(path), encoding="latin-1").load()


def _load_csv_file(path: Path) -> list[Document]:
    try:
        return CSVLoader(file_path=str(path), encoding="utf-8").load()  # one Document per row
    except (RuntimeError, UnicodeDecodeError):
        return CSVLoader(file_path=str(path), encoding="latin-1").load()


def load_file(path: Path, display_name: str | None = None) -> list[Document]:
    """Load one .txt / .pdf / .csv file. Blank pages/rows are dropped; `source` is the display name."""
    name = display_name or path.name
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loaded = PyPDFLoader(str(path)).load()  # one Document per page
    elif suffix == ".csv":
        loaded = _load_csv_file(path)
    elif suffix == ".txt":
        loaded = _load_text_file(path)
    else:
        raise DocumentLoadError(f"Unsupported file type '{suffix}' (use PDF or text files).")

    kept = []
    for doc in loaded:
        if doc.page_content and doc.page_content.strip():
            doc.metadata["source"] = name  # clean, readable citation label
            kept.append(doc)
    return kept


# --------------------------------------------------------------------------- #
# Sample documents (data/ folder or the CSV)
# --------------------------------------------------------------------------- #
def source_files() -> list[Path]:
    if config.DOC_SOURCE == "csv":
        try:
            return [config.find_csv_path()]
        except FileNotFoundError as exc:
            raise DocumentLoadError(str(exc)) from exc

    data_dir = config.DATA_DIR
    if not data_dir.is_dir():
        raise DocumentLoadError(f"Data folder not found: {data_dir}")
    files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in FOLDER_SUFFIXES)
    if not files:
        raise DocumentLoadError(
            f"No .txt or .pdf files found in {data_dir}. Add documents there "
            "(or set DOC_SOURCE=csv to use product_reviews_dataset.csv)."
        )
    return files


def load_documents() -> list[Document]:
    documents: list[Document] = []
    for path in source_files():
        try:
            docs = load_file(path)
        except Exception as exc:
            raise DocumentLoadError(f"Could not load '{path.name}': {exc}") from exc
        if not docs:
            logger.warning("'%s' produced no text (scanned PDF or empty file?)", path.name)
        logger.info("Loaded %s -> %d document(s)", path.name, len(docs))
        documents.extend(docs)
    if not documents:
        raise DocumentLoadError("The selected files contained no readable text.")
    return documents


# --------------------------------------------------------------------------- #
# Uploaded files (Streamlit)
# --------------------------------------------------------------------------- #
def load_uploaded(files: Iterable[tuple[str, bytes]]) -> tuple[list[Document], list[str]]:
    """Load uploaded (filename, bytes) pairs.

    A bad file never breaks the others: it is skipped and described in the returned
    list of error messages, so the UI can show a warning and keep working.
    """
    documents: list[Document] = []
    errors: list[str] = []
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024

    with tempfile.TemporaryDirectory(prefix="rag_upload_") as tmp:
        for index, (raw_name, data) in enumerate(files):
            name = Path(raw_name).name or f"file_{index}"
            suffix = Path(name).suffix.lower()
            if suffix not in UPLOAD_SUFFIXES:
                errors.append(f"'{name}': unsupported file type (use PDF or text files).")
                continue
            if not data:
                errors.append(f"'{name}': the file is empty.")
                continue
            if len(data) > max_bytes:
                errors.append(f"'{name}': larger than {config.MAX_UPLOAD_MB} MB.")
                continue

            temp_path = Path(tmp) / f"upload_{index}{suffix}"  # never trust uploaded names for paths
            temp_path.write_bytes(data)
            try:
                docs = load_file(temp_path, display_name=name)
            except Exception as exc:
                logger.warning("Could not read %s: %s", name, exc)
                errors.append(f"'{name}': could not be read ({type(exc).__name__}).")
                continue
            if not docs:
                errors.append(f"'{name}': no text found (a scanned PDF needs OCR first).")
                continue
            logger.info("Loaded upload %s -> %d document(s)", name, len(docs))
            documents.extend(docs)
    return documents, errors
