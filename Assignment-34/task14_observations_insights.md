# Task 14 – Observations & Insights (short answers)

## 1. Best summarization strategy for very long documents
**Map-reduce** (or refine) – the document must be **split**, because it will not fit into one prompt.
- Choose **map-reduce** as the default for very long documents: no length limit, simple, and the map calls are independent
  (so they can be run in parallel or retried one by one).
- Choose **refine** when the **order and flow** of the document matter (a story, a meeting from start to end, a transcript) and
  you can accept sequential, slower processing.
- Use **stuff** whenever the whole text fits (it is simplest and usually the most coherent); for a document of *any* length
  you can also combine them: stuff for short parts, map-reduce for the rest.

## 2. Trade-offs between speed and quality
| Method | LLM calls | Speed | Typical quality profile |
|---|---|---|---|
| prompt / stuff | 1 | fastest, cheapest | sees everything at once: usually the most coherent, but limited by the context window |
| map-reduce | n + 1 | fast if the map step runs in parallel | handles any length; loses links between chunks, so it can be less smooth |
| refine | n, sequential | slowest of the chunked methods | follows the document order and context; early content can be overwritten or over-weighted |
- More steps = more cost and latency, and more chances to drop details (each summarization step loses information).
- Chunk size matters: bigger chunks keep more context but make each call heavier; smaller chunks are cheap but fragment the text.
- These are tendencies, not guarantees: check the summaries of your own documents and model (Task 12).

## 3. Real-world use cases of each method
- **Prompt-based / stuff:** news articles, emails, one meeting's notes, a short report, a support ticket thread – anything that fits.
- **Map-reduce:** long reports, many documents at once (for example hundreds of customer reviews), call-centre transcripts,
  legal or financial filings, book chapters – where size is the problem and speed or parallelism helps.
- **Refine:** long transcripts or meetings summarized in order, research papers where each section builds on the previous one,
  stories, case histories – where a running, ordered summary is wanted.
