"""AstraDB (DataStax) connection and vector-store helpers (Tasks 2 and 4).

* validate_credentials()  checks the token / endpoint / collection name BEFORE any network call
* verify_connection()     talks to the Data API with `astrapy` and lists the collections
* get_vector_store()      LangChain `AstraDBVectorStore` (creates the collection if it does not exist)
* ensure_indexed()        idempotent ingestion: deterministic chunk ids + skip when already stored
* count_chunks(), delete_document(), drop_collection()   to inspect and clean the stored data
"""
from __future__ import annotations

import inspect
import re
import time
from dataclasses import dataclass
from functools import lru_cache

from astrapy import DataAPIClient
from langchain_astradb import AstraDBVectorStore
from langchain_core.embeddings import Embeddings

from app import config
from app.logger import get_logger
from app.pdf_loader import PreparedPdf

logger = get_logger(__name__)

MAX_COUNT = 100_000
_COLLECTION_NAME = re.compile(r"^[A-Za-z0-9_]{1,48}$")
HINTS = (
    "Check that: (1) the token is an *Application Token* starting with 'AstraCS:', "
    "(2) the endpoint is the full 'API Endpoint' URL of the database, "
    "(3) the database is Active (resume it in the Astra console if it is hibernated), "
    "(4) your internet connection works."
)


class AstraConfigError(RuntimeError):
    """Raised when the AstraDB settings are missing or malformed."""


class AstraConnectionError(RuntimeError):
    """Raised when AstraDB cannot be reached or rejects the credentials."""


class VectorStoreError(RuntimeError):
    """Raised when the vector store cannot be created or written."""


@dataclass
class ConnectionInfo:
    endpoint: str
    keyspace: str
    collections: list[str]
    database_name: str = ""
    region: str = ""


@dataclass
class IngestResult:
    doc_id: str
    name: str
    chunks: int
    skipped: bool          # True = the PDF was already stored, nothing was embedded
    seconds: float


# --------------------------------------------------------------------------- #
# Credentials and connection (Task 2)
# --------------------------------------------------------------------------- #
def validate_credentials() -> None:
    """Fail early, with a clear message, when the settings are missing or malformed."""
    problems = []
    if not config.ASTRA_TOKEN:
        problems.append("ASTRA_DB_APPLICATION_TOKEN is not set (it looks like 'AstraCS:...').")
    elif not config.ASTRA_TOKEN.startswith("AstraCS:"):
        problems.append("ASTRA_DB_APPLICATION_TOKEN should start with 'AstraCS:'. "
                        "Copy the Application Token, not the Client ID or Client Secret.")
    if not config.ASTRA_ENDPOINT:
        problems.append("ASTRA_DB_API_ENDPOINT is not set "
                        "(it looks like 'https://<DB-ID>-<REGION>.apps.astra.datastax.com').")
    elif not config.ASTRA_ENDPOINT.startswith("https://"):
        problems.append("ASTRA_DB_API_ENDPOINT must be the full URL starting with 'https://'.")
    if not _COLLECTION_NAME.match(config.ASTRA_COLLECTION):
        problems.append(f"ASTRA_COLLECTION '{config.ASTRA_COLLECTION}' is invalid: use only letters, "
                        "digits and underscores (max 48 characters).")
    if problems:
        raise AstraConfigError("AstraDB settings problem:\n  - " + "\n  - ".join(problems)
                               + "\nAdd them to your .env file (see .env.example).")


@lru_cache(maxsize=4)
def _database(token: str, endpoint: str, keyspace: str | None):
    client = DataAPIClient(token=token)
    return client.get_database(endpoint, keyspace=keyspace)


def get_database():
    validate_credentials()
    return _database(config.ASTRA_TOKEN, config.ASTRA_ENDPOINT, config.ASTRA_KEYSPACE)


def verify_connection() -> ConnectionInfo:
    """Task 2: connect with token + endpoint and prove it works by listing the collections."""
    db = get_database()
    try:
        collections = list(db.list_collection_names())
    except Exception as exc:
        raise AstraConnectionError(
            f"Could not connect to AstraDB ({type(exc).__name__}): {exc}\n{HINTS}"
        ) from exc

    info = ConnectionInfo(
        endpoint=config.ASTRA_ENDPOINT,
        keyspace=config.ASTRA_KEYSPACE or "(default keyspace)",
        collections=collections,
    )
    try:  # optional extra details; needs a token with permission for the DevOps API
        db_info = db.info()
        info.database_name = str(getattr(db_info, "name", "") or "")
        info.region = str(getattr(db_info, "region", "") or "")
    except Exception:
        pass
    return info


# --------------------------------------------------------------------------- #
# Vector store (Task 4)
# --------------------------------------------------------------------------- #
def get_vector_store(embeddings: Embeddings, collection_name: str | None = None) -> AstraDBVectorStore:
    """LangChain AstraDBVectorStore. The collection is created on first use (dimension from the embeddings)."""
    validate_credentials()
    kwargs: dict = {
        "collection_name": collection_name or config.ASTRA_COLLECTION,
        "embedding": embeddings,
        "token": config.ASTRA_TOKEN,
        "api_endpoint": config.ASTRA_ENDPOINT,
        "metric": "cosine",
    }
    if config.ASTRA_KEYSPACE:  # the parameter was renamed from `namespace` to `keyspace` in newer versions
        params = inspect.signature(AstraDBVectorStore.__init__).parameters
        kwargs["keyspace" if "keyspace" in params else "namespace"] = config.ASTRA_KEYSPACE
    try:
        return AstraDBVectorStore(**kwargs)
    except Exception as exc:
        message = str(exc)
        hint = (" The collection was probably created with a different embedding dimension: "
                "set ASTRA_COLLECTION to a new name." if "dimension" in message.lower() else f"\n{HINTS}")
        raise VectorStoreError(
            f"Could not open the AstraDB collection '{kwargs['collection_name']}' "
            f"({type(exc).__name__}): {message}{hint}"
        ) from exc


def collection_exists(name: str | None = None) -> bool:
    return (name or config.ASTRA_COLLECTION) in get_database().list_collection_names()


def count_chunks(doc_id: str | None = None, collection_name: str | None = None) -> int:
    """How many chunks are stored (for one PDF when `doc_id` is given). Returns 0 if the collection is missing."""
    name = collection_name or config.ASTRA_COLLECTION
    db = get_database()
    try:
        if name not in db.list_collection_names():
            return 0
        flt = {"metadata.doc_id": doc_id} if doc_id else {}  # metadata is stored under 'metadata.'
        return int(db.get_collection(name).count_documents(flt, upper_bound=MAX_COUNT))
    except Exception as exc:
        if type(exc).__name__ == "TooManyDocumentsToCountException":
            return MAX_COUNT
        raise AstraConnectionError(f"Could not count the stored chunks ({type(exc).__name__}): {exc}") from exc


def ensure_indexed(store: AstraDBVectorStore, prepared: PreparedPdf, force: bool = False) -> IngestResult:
    """Embed and store the PDF's chunks in AstraDB, unless exactly these chunks are already stored.

    Chunk ids are deterministic (`<doc_id>-<index>`), so re-running never creates duplicates,
    and the id changes whenever the file content or the chunk / embedding settings change.
    """
    started = time.perf_counter()
    expected = len(prepared.chunks)
    existing = count_chunks(prepared.doc_id)
    if not force and existing == expected:
        logger.info("PDF %s already stored (%d chunks); skipping", prepared.name, existing)
        return IngestResult(prepared.doc_id, prepared.name, expected, True, time.perf_counter() - started)
    try:
        if existing:  # partial or stale copy: replace it cleanly
            store.delete_by_metadata_filter({"doc_id": prepared.doc_id})
        store.add_documents(prepared.chunks, ids=prepared.ids)
    except Exception as exc:
        message = str(exc)
        hint = (" The collection was created with a different embedding dimension: "
                "set ASTRA_COLLECTION to a new name." if "dimension" in message.lower() else "")
        raise VectorStoreError(
            f"Could not store the embeddings in AstraDB ({type(exc).__name__}): {message}{hint}"
        ) from exc
    logger.info("Stored %d chunks of %s in AstraDB", expected, prepared.name)
    return IngestResult(prepared.doc_id, prepared.name, expected, False, time.perf_counter() - started)


def delete_document(store: AstraDBVectorStore, doc_id: str) -> int:
    """Remove all chunks of one PDF. Returns how many were deleted."""
    try:
        return int(store.delete_by_metadata_filter({"doc_id": doc_id}))
    except Exception as exc:
        raise VectorStoreError(f"Could not delete the document ({type(exc).__name__}): {exc}") from exc


def drop_collection(name: str | None = None) -> None:
    """Delete the WHOLE collection (all PDFs). Use with care."""
    target = name or config.ASTRA_COLLECTION
    try:
        get_database().drop_collection(target)
    except Exception as exc:
        raise AstraConnectionError(f"Could not drop '{target}' ({type(exc).__name__}): {exc}") from exc
