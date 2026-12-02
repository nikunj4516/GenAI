"""Chunking (Task 3), embeddings + FAISS vector store + retriever (Task 4)."""
from __future__ import annotations

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.logger import get_logger

logger = get_logger(__name__)


class VectorStoreError(RuntimeError):
    """Raised when embeddings or the vector store cannot be created."""


def split_documents(
    documents: list[Document], chunk_size: int | None = None, chunk_overlap: int | None = None
) -> list[Document]:
    """Task 3: RecursiveCharacterTextSplitter with configurable chunk_size / chunk_overlap."""
    size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    return splitter.split_documents(documents)


def get_embeddings() -> Embeddings:
    """Task 4: HuggingFace sentence-transformers embeddings (local, no API key)."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:  # missing package, no internet on first download, bad model name
        raise VectorStoreError(f"Could not load embedding model '{config.EMBEDDING_MODEL}': {exc}") from exc


def build_vector_store(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    if not chunks:
        raise VectorStoreError("No chunks to index.")
    try:
        return FAISS.from_documents(chunks, embeddings)
    except Exception as exc:
        raise VectorStoreError(f"Could not build the FAISS index: {exc}") from exc


def get_retriever(store: FAISS, k: int | None = None) -> VectorStoreRetriever:
    return store.as_retriever(search_type="similarity", search_kwargs={"k": k or config.TOP_K})


@dataclass
class KnowledgeBase:
    """Everything built from a set of documents: the FAISS index plus summary numbers."""

    store: FAISS
    num_documents: int
    num_chunks: int
    sources: list[str]

    def make_retriever(self, k: int | None = None) -> VectorStoreRetriever:
        return get_retriever(self.store, min(k or config.TOP_K, self.num_chunks))


def build_knowledge_base(documents: list[Document], embeddings: Embeddings) -> KnowledgeBase:
    """documents -> chunks -> embeddings -> FAISS (in memory)."""
    if not documents:
        raise VectorStoreError("No documents to index.")
    chunks = split_documents(documents)
    logger.info("Embedding %d chunks from %d documents ...", len(chunks), len(documents))
    store = build_vector_store(chunks, embeddings)
    sources = sorted({d.metadata.get("source", "unknown") for d in documents})
    return KnowledgeBase(store=store, num_documents=len(documents), num_chunks=len(chunks), sources=sources)
