"""Chunking (Task 2), embeddings (Task 3), FAISS vector store + retriever (Task 4)."""
from __future__ import annotations

import json

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.document_loader import load_documents, source_files
from app.logger import get_logger

logger = get_logger(__name__)

META_FILE = "meta.json"


class VectorStoreError(RuntimeError):
    """Raised when embeddings or the vector store cannot be created."""


# --------------------------------------------------------------------------- #
# Task 2: chunking
# --------------------------------------------------------------------------- #
def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


# --------------------------------------------------------------------------- #
# Task 3: embeddings
# --------------------------------------------------------------------------- #
def get_embeddings() -> Embeddings:
    """HuggingFace sentence-transformers embeddings (runs locally, no API key)."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:  # missing package, no internet on first download, bad model name
        raise VectorStoreError(f"Could not load embedding model '{config.EMBEDDING_MODEL}': {exc}") from exc


# --------------------------------------------------------------------------- #
# Task 4: FAISS store + retriever
# --------------------------------------------------------------------------- #
def _fingerprint() -> dict:
    files = source_files()
    return {
        "doc_source": config.DOC_SOURCE,
        "files": [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files],
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "embedding_model": config.EMBEDDING_MODEL,
    }


def build_vector_store(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    if not chunks:
        raise VectorStoreError("No chunks to index.")
    return FAISS.from_documents(chunks, embeddings)


def load_or_build_vector_store(embeddings: Embeddings | None = None, force_rebuild: bool = False) -> FAISS:
    """Load the saved FAISS index if it matches the documents/settings, otherwise rebuild it."""
    embeddings = embeddings if embeddings is not None else get_embeddings()
    store_dir = config.VECTORSTORE_DIR
    fingerprint = _fingerprint()
    meta_path = store_dir / META_FILE

    if not force_rebuild and meta_path.is_file() and (store_dir / "index.faiss").is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fingerprint:
                # Safe: this pickle was written by this very project, never downloaded.
                store = FAISS.load_local(str(store_dir), embeddings, allow_dangerous_deserialization=True)
                logger.info("Loaded FAISS index from disk (%d chunks)", meta.get("num_chunks", -1))
                return store
            logger.info("Documents or settings changed; rebuilding the FAISS index.")
        except Exception as exc:
            logger.warning("Could not load saved FAISS index (%s); rebuilding.", exc)

    documents = load_documents()
    chunks = split_documents(documents)
    logger.info("Embedding %d chunks from %d documents ...", len(chunks), len(documents))
    store = build_vector_store(chunks, embeddings)
    try:
        store_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(store_dir))
        meta_path.write_text(
            json.dumps(
                {"fingerprint": fingerprint, "num_documents": len(documents), "num_chunks": len(chunks)},
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Could not save the FAISS index (continuing in memory): %s", exc)
    return store


def get_retriever(store: FAISS, k: int | None = None) -> VectorStoreRetriever:
    return store.as_retriever(search_type="similarity", search_kwargs={"k": k or config.TOP_K})
