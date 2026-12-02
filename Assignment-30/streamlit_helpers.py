"""Shared Streamlit helpers (Tasks 7, 8, 10): cached models, dynamic document loading, formatting."""
from __future__ import annotations

import hashlib

import streamlit as st

from app.document_loader import load_documents, load_uploaded
from app.llm import get_llm
from app.vector_store import KnowledgeBase, build_knowledge_base, get_embeddings

Payload = tuple[tuple[str, bytes], ...]


@st.cache_resource(show_spinner="Loading the embedding model ...")
def load_embeddings():
    return get_embeddings()


@st.cache_resource(show_spinner="Connecting to Groq ...")
def load_llm():
    return get_llm()


@st.cache_resource(show_spinner="Reading, splitting and embedding your documents ...", max_entries=3)
def build_kb_from_uploads(payload: Payload) -> tuple[KnowledgeBase | None, tuple[str, ...]]:
    """Dynamic loading: uploaded files -> chunks -> embeddings -> FAISS. Cached per file set."""
    documents, errors = load_uploaded(payload)
    if not documents:
        return None, tuple(errors)
    return build_knowledge_base(documents, load_embeddings()), tuple(errors)


@st.cache_resource(show_spinner="Indexing the sample documents ...")
def build_kb_from_samples() -> KnowledgeBase:
    return build_knowledge_base(load_documents(), load_embeddings())


def uploads_to_payload(files) -> Payload:
    """Streamlit UploadedFile objects -> hashable (name, bytes) pairs."""
    return tuple((f.name, f.getvalue()) for f in files)


def payload_key(payload: Payload) -> str:
    digest = hashlib.sha256()
    for name, data in payload:
        digest.update(name.encode("utf-8", errors="replace"))
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()[:16]


def format_sources(docs) -> list[str]:
    """Markdown lines for the 'Sources' expander (file, page and a short preview)."""
    lines = []
    for doc in docs:
        page = doc.metadata.get("page")
        where = doc.metadata.get("source", "unknown") + (f", page {page + 1}" if isinstance(page, int) else "")
        preview = " ".join(doc.page_content.split())[:220]
        lines.append(f"**{where}** - {preview}...")
    return lines
