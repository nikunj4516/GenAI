# Task 4 – Why the Stuff Chain is needed (conceptual)

## 1. What is a stuff summarization chain?
A chain that "**stuffs**" all documents into **one prompt** and makes **one LLM call**:
`documents → (joined into one text) → summarize prompt → LLM → summary`. In LangChain it is
`load_summarize_chain(llm, chain_type="stuff")`. It is the simplest chain type: one prompt, one call, one answer.

Compared with a hand-written prompt (Task 2), the stuff chain gives the same operation behind a **standard interface**:
it takes LangChain `Document` objects, so the same code works with loaders and splitters, and switching to
`map_reduce` or `refine` later only means changing `chain_type`.

## 2. When is it suitable?
- The whole text **fits into the model's context window** together with the instructions and the summary
  (for example articles, short reports, meeting notes; with modern large-context models also fairly long texts).
- You want the **best coherence**: the model sees everything at once, so it can connect facts from the start and the end.
- You want the **cheapest and fastest** option: one call, no extra steps.

## 3. Limitations of the stuff chain
- **Context limit:** if the text is longer than the window the call fails or (worse, for example in Ollama with a small
  `num_ctx`) the text is silently cut and part of the document is never summarized.
- **Cost grows with length:** every token of the document is paid for in that one call.
- **Quality on very long input:** even when it fits, models can pay less attention to the middle of a very long prompt,
  so details can be missed.
- **No way to continue:** one call, so nothing can be parallelized or resumed; if it fails you start again.
