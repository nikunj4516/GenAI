# Task 11 – Observations & Insights (short answers)

## 1. Difference between PDF Q&A and conversational PDF Q&A
- **PDF Q&A** treats every question alone: question → search the PDF → answer. Each question must contain all the words
  needed to find the answer, and the bot forgets everything afterwards.
- **Conversational PDF Q&A** keeps the earlier questions and answers and uses them in two places: to turn a follow-up
  ("What is its runtime?") into a standalone search question, and in the prompt so the model understands what "it",
  "that" or "the previous point" means. The facts still come only from the PDF.

## 2. Role of message history in follow-up questions
- A follow-up such as "Explain more" has almost no searchable words. Without history the retriever fetches random chunks
  (this is what Task 6 shows) and the model has no idea what to explain.
- The history supplies the missing subject: it is used to rewrite the question ("Explain more about the story of Avatar")
  before retrieval and it is sent in the `MessagesPlaceholder` so the model can resolve references.
- The history is never a source of facts: the prompt says the answer must come from the retrieved PDF text, otherwise
  "I don't know".

## 3. Trade-offs between long memory and performance
- Every remembered message is sent again with every question, so a longer memory means **more tokens → higher cost and
  slower answers**, and it can hit the model's context limit.
- Long histories also add noise: old, unrelated topics can distract the model or the rewriting step.
- The benefit is that the bot can handle references to things said much earlier.
- Practical answer: remember a limited number of recent messages (here 8 messages / about 1500 tokens), which is enough for
  normal follow-ups, and keep the retrieved context (k = 4 chunks) small.

## 4. How trimming history affects answer quality
- Trimming keeps the newest messages and drops the oldest ones, so cost and latency stay bounded.
- Follow-ups about recent turns keep working. A question about something that was trimmed ("the first movie I asked
  about") can no longer be resolved: a well-grounded bot should then say it does not know or ask what you mean, and a
  weaker one may answer about the wrong topic. Task 8, Part C shows this with a large and a tiny memory.
- Trimming by whole question/answer pairs (never leaving an orphaned answer) avoids confusing the model; a token limit
  protects against very long answers, a message limit is simpler. Dropping old messages is safe for facts, because facts
  are re-retrieved from the PDF each turn.
