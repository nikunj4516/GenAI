# Task 11: Observations & Insights

## 1. Difference Between Normal RAG and Conversational RAG

| Normal RAG | Conversational RAG |
|------------|--------------------|
| Every question is independent | Questions are connected through conversation history |
| Stores no previous messages | Stores human and AI messages after each turn |
| Retrieves using the raw question only | Rewrites follow-ups into standalone questions before retrieval |
| Fails on "Explain more" or "What about the previous point?" | Understands follow-ups and pronouns like "it" or "that" |
| Simple: question, retrieve, answer | Needs history storage, trimming and a history-aware step |

### Observation

In our bot, a follow-up such as "Explain more about the steps of that pipeline" was rewritten into a standalone question about the RAG pipeline. The retriever then returned the right chunks. Without the rewrite, a plain retriever would only see words like "explain" and "that" and would return unrelated text, so the bot would answer "I don't know".

## 2. Role of Message History in Follow-Up Questions

- **Resolves references:** History tells the model what "it", "that", "the previous point" and "explain more" refer to.
- **Improves retrieval:** The history and the latest question are combined into a standalone search query, so the vector search finds the right chunks.
- **Keeps the conversation natural:** Users do not need to repeat the full context in every question.
- **Not a source of facts:** The prompt tells the model to use history only to understand the question. Facts must still come from the retrieved documents, which keeps answers grounded.

## 3. Trade-Offs Between Long Memory and Performance

| Long memory | Short memory |
|-------------|--------------|
| Can refer back to early turns | Forgets older topics |
| More input tokens, so higher cost per request | Cheaper and smaller prompts |
| Higher latency | Faster responses |
| Risk of hitting the model's context window limit | Stays well inside the limit |
| Old, irrelevant turns can distract the model | Focused on the recent topic |

### Observation

A short window (this project keeps the last 6 messages, which is 3 question and answer turns) gave a good balance for document Q&A, because most follow-ups refer to the last answer. Very long conversations would benefit from summarizing older messages instead of keeping them word for word.

## 4. How Trimming Affects Answer Quality

- **Positive:** Prompts stay short, latency and cost stay low, and the model focuses on recent context.
- **Negative:** A follow-up that depends on a message that was already trimmed cannot be resolved. The rewritten question loses its topic and retrieval can return the wrong chunks, so the bot answers "I don't know" or asks for clarification.
- **Well-formed history:** The history always starts with a human message after trimming, so the model never sees an answer without its question.
- **Choosing a limit:** Limiting by messages is simple and predictable. Limiting by tokens protects the context window better when messages have very different lengths. Task 8 demonstrates both.

## Limitations of This Project

- The condense step adds one extra LLM call on every follow-up turn.
- History is stored in memory only, so it is lost when the app restarts and is not shared between servers.
- Token counting is an estimate (about 4 characters per token), not the model's exact tokenizer.
- Retrieval is plain top-k similarity, so questions that need information from the whole document set (for example summarizing everything) are only partially covered.
- The sample documents are small. Real PDFs and large text collections work the same way but take longer to embed the first time.
