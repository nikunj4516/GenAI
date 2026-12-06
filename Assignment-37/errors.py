"""One tuple with every expected setup/runtime error, so scripts can print a friendly message."""
from app.astra import AstraConfigError, AstraConnectionError, VectorStoreError
from app.embeddings import EmbeddingError
from app.llm import LLMConfigError
from app.pdf_loader import PDFLoadError
from app.rag import RAGError

SETUP_ERRORS = (
    AstraConfigError,
    AstraConnectionError,
    VectorStoreError,
    EmbeddingError,
    LLMConfigError,
    PDFLoadError,
    RAGError,
)
