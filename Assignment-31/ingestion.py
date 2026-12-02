"""
ingestion.py - PDFs -> pages -> chunks -> vector store -> retriever (Tasks 1-4).

    pdf_paths()            the PDF files of data/pdfs/                                       (Task 1)
    load_pdfs()            PyPDFLoader: one Document per PAGE, with cleaned text             (Task 1)
    split_documents()      RecursiveCharacterTextSplitter (size 1200, overlap 150)           (Task 2)
    get_vectorstore()      FAISS store with OpenAI / Ollama embeddings, saved on disk        (Tasks 3-4)
    get_retriever()        the store as a retriever (top-k similarity search)                (Task 4)
    retriever_for_pdfs()   an in-memory retriever for PDFs that the user uploads (Streamlit app)
    format_docs()          retrieved chunks -> one context text for the prompt
    source_labels()        readable names of the retrieved chunks, e.g. "action_movies.pdf p.3: Avatar"
"""

import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

import models

TITLE_RE = re.compile(r"^Title: (.+)$", re.MULTILINE)


# ------------------------------------------------------------------ Task 1: load
def pdf_paths():
    return sorted(glob.glob(os.path.join(config.DOCS_DIR, "*.pdf")))


def _clean(text):
    """PDF text -> clean text: no trailing spaces, no 3+ blank lines, and a blank line before every movie entry,
    so that the splitter prefers to cut BETWEEN entries."""
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n(?=Title: )", "\n\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_pdfs(paths=None):
    """One Document per PDF page. page_content = the page text, metadata = source file and page number (0-based)."""
    paths = list(paths) if paths else pdf_paths()
    if not paths:
        raise FileNotFoundError(f"No PDF files in {config.DOCS_DIR}. Run:  python prepare_data.py   (or add your own PDFs)")
    pages = []
    for path in paths:
        try:
            loaded = PyPDFLoader(path).load()
        except Exception as error:
            raise ValueError(f"Could not read the PDF '{os.path.basename(path)}' ({type(error).__name__}). Is it a valid, unprotected PDF file?")
        for page in loaded:
            page.page_content = _clean(page.page_content)
            if page.page_content:                                  # skip empty pages (for example scanned images)
                pages.append(page)
    if not pages:
        raise ValueError("The PDFs contain no extractable text (scanned images need OCR).")
    return pages


# ------------------------------------------------------------------ Task 2: split
def split_documents(pages):
    """Split pages into chunks. Every chunk knows its file, page, the movies it describes and a readable label."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
                                              add_start_index=True)
    chunks = splitter.split_documents(pages)

    # last movie title seen BEFORE each page (an entry can run over a page break)
    page_text = {(p.metadata["source"], p.metadata["page"]): p.page_content for p in pages}
    title_before_page, last = {}, {}
    for p in sorted(pages, key=lambda p: (p.metadata["source"], p.metadata["page"])):
        src = p.metadata["source"]
        title_before_page[(src, p.metadata["page"])] = last.get(src)
        found = TITLE_RE.findall(p.page_content)
        if found:
            last[src] = found[-1].strip()

    for i, chunk in enumerate(chunks):
        source, page = chunk.metadata["source"], chunk.metadata["page"]
        start = chunk.metadata.get("start_index", 0)
        titles = [t.strip() for t in TITLE_RE.findall(chunk.page_content)]
        if not chunk.page_content.lstrip().startswith("Title:"):
            # the chunk begins in the middle of a movie entry: say which movie, so the text is never anonymous
            earlier = [m.group(1).strip() for m in TITLE_RE.finditer(page_text[(source, page)][:start + 1])]
            owner = earlier[-1] if earlier else title_before_page.get((source, page))
            if owner and "MOVIE GUIDE" not in chunk.page_content[:12]:
                chunk.page_content = f"Title: {owner} (continued)\n" + chunk.page_content
                titles = [owner] + [t for t in titles if t != owner]
        name = os.path.basename(source)
        chunk.metadata["file"] = name
        chunk.metadata["page_number"] = page + 1                   # human page number
        chunk.metadata["titles"] = titles
        chunk.metadata["chunk_id"] = f"chunk-{i:05d}"
        where = f"{name} p.{page + 1}"
        chunk.metadata["label"] = f"{where}: {', '.join(titles[:2])}" if titles else where
    return chunks


# ------------------------------------------------------------------ Tasks 3-4: vector store
def _signature():
    """Everything that changes the content of the store. If it changes, the store is rebuilt."""
    files = {os.path.basename(p): os.path.getsize(p) for p in pdf_paths()}
    return {"provider": config.LLM_PROVIDER, "embedding_model": models.embedding_name(),
            "chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP, "files": files}


def _store_folder():
    return os.path.join(config.VECTORSTORE_DIR, f"faiss_{config.LLM_PROVIDER}")


def get_vectorstore(rebuild=False, verbose=True):
    """The FAISS store of data/pdfs: loaded from disk when it is up to date, otherwise built and saved."""
    embeddings = models.get_embeddings()
    folder, info_file = _store_folder(), os.path.join(_store_folder(), "build_info.json")
    signature = _signature()

    if not rebuild and os.path.exists(info_file):
        try:
            with open(info_file, encoding="utf-8") as f:
                if json.load(f) == signature:
                    store = FAISS.load_local(folder, embeddings, allow_dangerous_deserialization=True)
                    if verbose:
                        print(f"Vector store : loaded from disk ({store.index.ntotal} chunks, {models.embedding_name()})")
                    return store
        except Exception:
            pass                                                  # damaged or old store: rebuild below

    pages = load_pdfs()
    chunks = split_documents(pages)
    if verbose:
        print(f"Vector store : embedding {len(chunks)} chunks from {len(pdf_paths())} PDFs with {models.embedding_name()} ...")
    store = FAISS.from_documents(chunks, embeddings)
    os.makedirs(folder, exist_ok=True)
    store.save_local(folder)
    with open(info_file, "w", encoding="utf-8") as f:
        json.dump(signature, f, indent=2)
    if verbose:
        print(f"Vector store : built and saved ({store.index.ntotal} chunks) -> {os.path.relpath(folder, config.ROOT)}")
    return store


def get_retriever(k=config.RETRIEVER_K, rebuild=False, verbose=True):
    """The store as a retriever: a Runnable that turns a question into the top-k chunks."""
    return get_vectorstore(rebuild, verbose).as_retriever(search_type="similarity", search_kwargs={"k": k})


def retriever_for_pdfs(paths, k=config.RETRIEVER_K):
    """In-memory retriever for the given PDF files (used for PDFs uploaded in the Streamlit app; nothing is saved)."""
    chunks = split_documents(load_pdfs(paths))
    return FAISS.from_documents(chunks, models.get_embeddings()).as_retriever(search_type="similarity", search_kwargs={"k": k})


# ------------------------------------------------------------------ helpers for prompts
def format_docs(docs):
    """Retrieved chunks -> one context text; every chunk starts with its source label."""
    return "\n\n".join(f"[source: {d.metadata.get('label', '?')}]\n{d.page_content}" for d in docs)


def source_labels(docs):
    """Unique source labels, in retrieval order."""
    seen, labels = set(), []
    for d in docs:
        label = d.metadata.get("label", "?")
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return labels
