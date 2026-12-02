"""Document loading (Task 1) with LangChain loaders: TextLoader, PyPDFLoader, CSVLoader."""
from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from app import config
from app.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".pdf"}


class DocumentLoadError(RuntimeError):
    """Raised when no usable documents can be loaded."""


def _load_text_file(path: Path) -> list[Document]:
    try:
        return TextLoader(str(path), encoding="utf-8").load()
    except (RuntimeError, UnicodeDecodeError):
        logger.warning("%s is not valid UTF-8; retrying with latin-1", path.name)
        return TextLoader(str(path), encoding="latin-1").load()


def _load_pdf_file(path: Path) -> list[Document]:
    return PyPDFLoader(str(path)).load()  # one Document per page


def _load_csv_file(path: Path) -> list[Document]:
    try:
        return CSVLoader(file_path=str(path), encoding="utf-8").load()  # one Document per row
    except (RuntimeError, UnicodeDecodeError):
        return CSVLoader(file_path=str(path), encoding="latin-1").load()


def source_files() -> list[Path]:
    """The files that make up the knowledge base for the configured DOC_SOURCE."""
    if config.DOC_SOURCE == "csv":
        try:
            return [config.find_csv_path()]
        except FileNotFoundError as exc:
            raise DocumentLoadError(str(exc)) from exc

    data_dir = config.DATA_DIR
    if not data_dir.is_dir():
        raise DocumentLoadError(f"Data folder not found: {data_dir}")
    files = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        raise DocumentLoadError(
            f"No .txt or .pdf files found in {data_dir}. Add your documents there "
            "(or set DOC_SOURCE=csv to use product_reviews_dataset.csv)."
        )
    return files


def load_documents() -> list[Document]:
    """Load every source file into LangChain Documents (blank pages/rows are dropped)."""
    documents: list[Document] = []
    for path in source_files():
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                loaded = _load_pdf_file(path)
            elif suffix == ".csv":
                loaded = _load_csv_file(path)
            else:
                loaded = _load_text_file(path)
        except Exception as exc:
            raise DocumentLoadError(f"Could not load '{path.name}': {exc}") from exc

        kept = 0
        for doc in loaded:
            if doc.page_content and doc.page_content.strip():
                doc.metadata["source"] = path.name  # clean, readable citation label
                documents.append(doc)
                kept += 1
        if kept == 0:
            logger.warning("'%s' produced no text (scanned PDF or empty file?)", path.name)
        logger.info("Loaded %s -> %d document(s)", path.name, kept)

    if not documents:
        raise DocumentLoadError("The selected files contained no readable text.")
    return documents
