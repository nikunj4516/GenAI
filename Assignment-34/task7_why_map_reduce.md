# Task 7 – Why Map-Reduce is needed (conceptual)

## 1. Why do large documents need map-reduce summarization?
- A **book, long report or transcript** can be larger than the model's **context window**, so a stuff chain (one prompt) is
  impossible.
- Even when it would fit, a huge prompt is **expensive and slow**, and the model may overlook details in the middle.
- Map-reduce **splits the document into chunks that each fit easily**, so there is no length limit: a document of any size
  becomes a number of small, cheap, independent calls plus one final call.

## 2. How do the map and reduce steps work?
1. **Split:** the text is cut into chunks (here with `RecursiveCharacterTextSplitter`, 3000 characters, overlap 200).
2. **Map:** the LLM summarizes **every chunk separately** with the map prompt. The chunk summaries do not depend on each other,
   so these calls could run in parallel.
3. **Reduce:** all chunk summaries are put together into **one prompt**, and the LLM writes the **final summary** with the
   combine prompt. (If the chunk summaries together are still too long for one prompt, LangChain first *collapses* them:
   it summarizes groups of summaries, repeating until they fit.)

`chunks → [summary 1, summary 2, … summary n] → one final summary`   (n map calls + 1 reduce call)

**Trade-offs:** it handles any length and is parallelizable, but a chunk summary cannot see the other chunks, so context that
spans chunks can be lost and the final text can read less smoothly than a stuff-chain summary.
