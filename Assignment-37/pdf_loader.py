"""PDF loading and splitting (Task 3) with LangChain's PyPDFLoader + RecursiveCharacterTextSplitter."""
from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.logger import get_logger

logger = get_logger(__name__)


class PDFLoadError(RuntimeError):
    """Raised when a PDF cannot be read or contains no text."""


@dataclass
class PreparedPdf:
    """A PDF ready for embedding: chunks with clean metadata and deterministic ids."""

    name: str
    doc_id: str
    pages: int
    chunks: list[Document]
    ids: list[str]


def compute_doc_id(data: bytes) -> str:
    """Id of one PDF *as indexed*: file content + chunk settings + embedding model.

    The same file with the same settings always gets the same id (so it is never stored twice);
    changing the content or any setting gives a new id.
    """
    digest = hashlib.sha256(data)
    digest.update(f"|{config.CHUNK_SIZE}|{config.CHUNK_OVERLAP}|{config.EMBEDDING_MODEL}".encode())
    return digest.hexdigest()[:16]


def load_pdf(path: Path | str) -> list[Document]:
    """Task 3: one Document per page (blank pages are dropped)."""
    try:
        pages = PyPDFLoader(str(path)).load()
    except Exception as exc:  # corrupt file, encrypted file, ...
        raise PDFLoadError(f"Could not read the PDF ({type(exc).__name__}): {exc}") from exc
    pages = [p for p in pages if p.page_content and p.page_content.strip()]
    if not pages:
        raise PDFLoadError("The PDF has no extractable text (a scanned PDF needs OCR first).")
    return pages


def split_documents(
    pages: list[Document], chunk_size: int | None = None, chunk_overlap: int | None = None
) -> list[Document]:
    size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    return splitter.split_documents(pages)


def _prepare(name: str, data: bytes, pages: list[Document]) -> PreparedPdf:
    doc_id = compute_doc_id(data)
    total_pages = max((int(p.metadata.get("total_pages", 0)) for p in pages), default=0) or len(pages)
    chunks = split_documents(pages)
    clean_chunks, ids = [], []
    for index, chunk in enumerate(chunks):
        # Only simple, predictable metadata keys go to AstraDB (page is 0-based as in PyPDF).
        chunk.metadata = {
            "source": name,
            "page": int(chunk.metadata.get("page", 0)),
            "total_pages": total_pages,
            "doc_id": doc_id,
            "chunk_index": index,
            "start_index": int(chunk.metadata.get("start_index", 0)),
        }
        clean_chunks.append(chunk)
        ids.append(f"{doc_id}-{index:05d}")
    if not clean_chunks:
        raise PDFLoadError("The PDF produced no text chunks.")
    return PreparedPdf(name=name, doc_id=doc_id, pages=total_pages, chunks=clean_chunks, ids=ids)


def prepare_pdf_bytes(name: str, data: bytes) -> PreparedPdf:
    """Validate, load and split an uploaded PDF (bytes)."""
    name = Path(name).name or "document.pdf"
    if not data:
        raise PDFLoadError("The file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise PDFLoadError(f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
    if not data.lstrip()[:5] == b"%PDF-":
        raise PDFLoadError("This does not look like a PDF file.")
    with tempfile.TemporaryDirectory(prefix="pdf_upload_") as tmp:
        temp_path = Path(tmp) / "upload.pdf"  # never trust uploaded names for paths
        temp_path.write_bytes(data)
        pages = load_pdf(temp_path)
    return _prepare(name, data, pages)


def prepare_pdf_path(path: Path | str) -> PreparedPdf:
    """Load and split a PDF from disk (used by the command-line tasks)."""
    path = Path(path)
    if not path.is_file():
        raise PDFLoadError(f"PDF not found: {path}\nPut a PDF there or set PDF_PATH in .env.")
    return prepare_pdf_bytes(path.name, path.read_bytes())
