"""Core package for Assignment 37: PDF Query RAG with AstraDB (DataStax), LangChain and Streamlit."""
import sys

# Windows consoles often default to cp1252, which crashes on non-ASCII model output.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
