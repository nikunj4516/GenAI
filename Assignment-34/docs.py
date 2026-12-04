"""
docs.py - load and split the document (Tasks 1, 8).

    load_text(path)         the document as one string
    load_documents(path)    the same as a LangChain Document (TextLoader)
    split_text(text)        chunks (list of Documents) with RecursiveCharacterTextSplitter
    key_titles()            titles used by the coverage metric of Task 12
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(path=None):
    """Load the text file with LangChain's TextLoader (one Document)."""
    path = path or config.DOCUMENT_FILE
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run:  python prepare_data.py")
    return TextLoader(path, encoding="utf-8").load()


def load_text(path=None):
    return "\n\n".join(d.page_content for d in load_documents(path))


def split_text(text, chunk_size=None, chunk_overlap=None):
    """Split a text into chunks of about chunk_size characters (default 3000, overlap 200)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size or config.CHUNK_SIZE,
                                              chunk_overlap=config.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap)
    return splitter.create_documents([text])


def key_titles():
    """Titles of the 8 highest-grossing movies of the report (or [] for another document)."""
    try:
        with open(config.KEY_FACTS_FILE, encoding="utf-8") as f:
            return json.load(f)["key_titles"]
    except (OSError, ValueError, KeyError):
        return []
