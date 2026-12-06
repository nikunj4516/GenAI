# Task 10 – ChatPromptTemplate vs. normal PromptTemplate (notes)

These notes explain the **design difference**. What the models actually answered is printed by
`task10_compare_chat_vs_normal_prompt.py` – compare your own output with the points below; do not trust them blindly.

| | `PromptTemplate` | `ChatPromptTemplate` |
|---|---|---|
| Produces | one text (a `StringPromptValue`) | a list of messages with roles (a `ChatPromptValue`) |
| Roles (system / human / ai) | none – everything is one block | kept apart |
| Natural fit | plain LLMs (`HuggingFacePipeline` with flan-t5) | chat models (`ChatHuggingFace`) |
| What a chat model gets | the whole text as ONE human message | a real system message + a human message |
| What a plain LLM gets | the text as it is | the messages flattened to `System: ...` / `Human: ...` text |
| History / examples | have to be pasted into the text | can be added as more messages (`MessagesPlaceholder`) |

## Why the shape can matter
* A chat model such as Qwen2.5-Instruct or Mistral-Instruct was trained on conversations written in a **chat template**
  (special tokens that mark who speaks). `ChatHuggingFace` writes the messages into that template. A normal prompt
  string sent to the same model bypasses it, so the model may continue the text instead of answering.
* A **system message** is the place for rules that must hold for every question (role, length, "use only the given
  information"). Keeping it separate from the question makes the prompt easier to reuse and to change.
* A model that is **not** a chat model (flan-t5) has no chat template. For it, both templates end up as plain text; the only
  difference is the `System:` / `Human:` labels, and they may help, change nothing, or confuse a small model.

## Practical rule
Use `ChatPromptTemplate` with chat/instruct models (and whenever you need roles or history); use `PromptTemplate` for
single-text tasks and for models without a chat format. Try both on your own prompts – with small models the result varies.
