# Task 10 – Understanding the Refine Chain (conceptual)

## 1. How does refine summarization work?
Refine builds **one summary step by step**, walking through the chunks **in order**:
1. Summarize the **first chunk** (initial summary).
2. For every **next chunk**, give the LLM the *current summary* **and** the *new chunk* and ask it to **refine** (update)
   the summary with any important new information.
3. The summary after the **last chunk** is the final summary.

`chunk 1 → summary₁`;  `summary₁ + chunk 2 → summary₂`;  `summary₂ + chunk 3 → summary₃` … (n LLM calls for n chunks)

Because each step carries the summary forward, the model always knows what has been said so far, so the result keeps the
**order and context** of the document.

## 2. Difference between map-reduce and refine
| | Map-Reduce | Refine |
|---|---|---|
| Flow | summarize every chunk **independently**, then combine once | summarize chunks **one after another**, updating one summary |
| LLM calls | n (map) + 1 (reduce) | n (sequential) |
| Parallelizable | map step: yes, in principle (chunks are independent) | **no**: step k needs the result of step k−1 |
| Context between chunks | lost during map; only the reduce step sees all summaries | carried forward in the running summary |
| Typical strength | speed on big documents, simple, robust | coherent, story-like summaries that follow the document order |
| Typical weakness | chunk summaries cannot see each other; less smooth | slower; early chunks can be over-weighted, and details can be overwritten or forgotten as the summary is rewritten again and again |
