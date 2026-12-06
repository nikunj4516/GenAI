"""Task 3: Load & Split the PDF Document.

  1. Load a PDF with LangChain's PyPDFLoader (one Document per page)
  2. Split the text into chunks (RecursiveCharacterTextSplitter)
  3. Prepare the documents for embedding: clean metadata + deterministic ids

This task needs no AstraDB connection and no API key.

Run:  python "PART 3 — Load & Split PDF Document/task3_load_and_split_pdf.py" [path/to/file.pdf]
(default PDF: data/sample_document.pdf, or PDF_PATH from .env)
"""
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.pdf_loader import PDFLoadError, load_pdf, prepare_pdf_path, split_documents  # noqa: E402


def main() -> int:
    pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.PDF_PATH
    print("=" * 70)
    print("TASK 3: Load & Split the PDF")
    print("=" * 70)
    print(f"PDF: {pdf_path}")

    try:
        pages = load_pdf(pdf_path)
        prepared = prepare_pdf_path(pdf_path)
    except PDFLoadError as exc:
        print(f"[FAIL] {exc}")
        return 1

    total_chars = sum(len(p.page_content) for p in pages)
    print(f"\n[1] Loaded {len(pages)} page(s), {total_chars:,} characters")
    print(f"    Sample (page 1): {' '.join(pages[0].page_content.split())[:200]}...")

    sizes = [len(c.page_content) for c in prepared.chunks]
    print(f"\n[2] Split with chunk_size={config.CHUNK_SIZE}, chunk_overlap={config.CHUNK_OVERLAP}")
    print(f"    Chunks: {len(prepared.chunks)} | length min={min(sizes)} avg={statistics.mean(sizes):.0f} max={max(sizes)}")
    print("\n    Effect of the settings:")
    print(f"    {'chunk_size':>10} {'overlap':>8} {'chunks':>7}")
    for size, overlap in [(300, 50), (500, 80), (800, 150), (1200, 200)]:
        trial = split_documents(pages, chunk_size=size, chunk_overlap=overlap)
        marker = "  <- configured" if (size, overlap) == (config.CHUNK_SIZE, config.CHUNK_OVERLAP) else ""
        print(f"    {size:>10} {overlap:>8} {len(trial):>7}{marker}")

    middle = len(prepared.chunks) // 2
    print("\n[3] Prepared for embedding (document id + one id per chunk)")
    print(f"    doc_id : {prepared.doc_id}")
    print(f"    chunk  : id={prepared.ids[middle]}")
    print(f"    metadata: {prepared.chunks[middle].metadata}")
    print(f"    text   : {' '.join(prepared.chunks[middle].page_content.split())[:240]}...")

    pages_seen = sorted({c.metadata["page"] + 1 for c in prepared.chunks})
    checks = {
        "every page produced chunks": pages_seen == list(range(1, prepared.pages + 1)),
        "chunk ids are unique": len(set(prepared.ids)) == len(prepared.ids),
        "no chunk is longer than chunk_size": max(sizes) <= config.CHUNK_SIZE,
        "the PDF needed chunking (more chunks than pages)": len(prepared.chunks) > len(pages),
    }
    print()
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
