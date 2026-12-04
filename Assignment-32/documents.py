"""Document knowledge base for the agent's `document_search` tool (BM25 keyword search).

No embedding model or download is needed, which keeps this tool simple and fast.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path

from langchain_community.document_loaders import CSVLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.logger import get_logger

logger = get_logger(__name__)


class DocumentLoadError(RuntimeError):
    """Raised when no usable documents can be loaded."""


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_text(path: Path) -> list[Document]:
    try:
        return TextLoader(str(path), encoding="utf-8").load()
    except (RuntimeError, UnicodeDecodeError):
        return TextLoader(str(path), encoding="latin-1").load()


def _load_csv(path: Path) -> list[Document]:
    try:
        return CSVLoader(file_path=str(path), encoding="utf-8").load()  # one Document per row
    except (RuntimeError, UnicodeDecodeError):
        return CSVLoader(file_path=str(path), encoding="latin-1").load()


def load_documents() -> list[Document]:
    if config.DOC_SOURCE == "csv":
        try:
            paths = [config.find_csv_path()]
        except FileNotFoundError as exc:
            raise DocumentLoadError(str(exc)) from exc
    else:
        if not config.DATA_DIR.is_dir():
            raise DocumentLoadError(f"Data folder not found: {config.DATA_DIR}")
        paths = sorted(p for p in config.DATA_DIR.rglob("*.txt") if p.is_file())
        if not paths:
            raise DocumentLoadError(f"No .txt files found in {config.DATA_DIR}.")

    documents: list[Document] = []
    for path in paths:
        try:
            loaded = _load_csv(path) if path.suffix.lower() == ".csv" else _load_text(path)
        except Exception as exc:
            raise DocumentLoadError(f"Could not load '{path.name}': {exc}") from exc
        for doc in loaded:
            if doc.page_content.strip():
                doc.metadata["source"] = path.name
                documents.append(doc)
    if not documents:
        raise DocumentLoadError("The documents contained no readable text.")
    return documents


def build_bm25_retriever(documents: list[Document], k: int | None = None) -> BM25Retriever:
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    ).split_documents(documents)
    return BM25Retriever.from_documents(chunks, k=k or config.DOC_TOP_K, preprocess_func=_tokenize)


_retriever: BM25Retriever | None = None
_lock = threading.Lock()


def get_retriever() -> BM25Retriever:
    """Built once, on first use."""
    global _retriever
    with _lock:
        if _retriever is None:
            _retriever = build_bm25_retriever(load_documents())
            logger.info("Document index ready: %d chunks", len(_retriever.docs))
        return _retriever


def search_documents(query: str, k: int | None = None) -> list[Document]:
    """Top-k chunks for the query; returns [] when no chunk shares a keyword with it."""
    retriever = get_retriever()
    scores = retriever.vectorizer.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top = [i for i in ranked[: k or config.DOC_TOP_K] if scores[i] > 0]
    return [retriever.docs[i] for i in top]
