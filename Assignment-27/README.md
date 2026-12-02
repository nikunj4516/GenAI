# GenAI Assignment 27 – Chatbots with Conversation History (LangChain)

A stateful chatbot that remembers earlier messages, keeps its history within a limit, and answers follow-up
questions. No fine-tuning; the focus is conversation management, not UI styling (a Streamlit page is optional and included).

## Folder structure

```
GenAI_Task(27)Nikunj/
├── data/Movie_recommendation.csv              the movie catalog used by the support bot (Task 6)
├── PART1_Messages_And_Placeholders/
│   ├── task1_chat_messages.py                  Task 1 – System/Human/AI messages (demo)
│   ├── task1_chat_messages_answers.md          Task 1 – the written answers
│   └── task2_messages_placeholder.py           Task 2 – ChatPromptTemplate + MessagesPlaceholder
├── PART2_Conversation_History/
│   ├── task3_basic_message_history.py          Task 3 – list of messages, append, pass full history
│   └── task4_trimming_chat_history.py          Task 4 – trim by count / by tokens, verify the bot
├── PART3_QA_Chatbot/
│   └── task5_qa_chatbot.py                     Task 5 – Q&A chatbot with follow-ups (+ --interactive)
├── PART4_Mini_Project/
│   ├── task6_stateful_chatbot.py               Task 6 – CineStream support bot (CLI)
│   ├── task6_streamlit_app.py                  Task 6 – optional Streamlit chat UI
│   └── task7_observations_insights.md          Task 7 – written answers
├── config.py  models.py  prompts.py  history.py  chatbot.py  catalog.py  support_bot.py  simulated.py   (shared modules)
├── run_all.py   requirements.txt   .env.example   .gitignore
```

**Modular design:** `models.py` creates the LLM; `prompts.py` holds the chat prompt (system message +
`MessagesPlaceholder("history")` + question); `history.py` stores and trims messages; `chatbot.py` is the memory loop
(ask → append → trim); `catalog.py` looks up movies in the CSV; `support_bot.py` combines them. A task file only
wires these modules together.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then edit .env
```

Choose the LLM in `.env` (any LLM is allowed): `LLM_PROVIDER=openai` (needs `OPENAI_API_KEY`, default model
`gpt-6-luna`) or `LLM_PROVIDER=ollama` (free; `ollama pull llama3`). History limits can be changed with
`MAX_HISTORY_MESSAGES` (default 16) and `MAX_HISTORY_TOKENS` (default 1000).

## Run

```bash
python run_all.py                                                    # Tasks 1-6
python PART3_QA_Chatbot/task5_qa_chatbot.py --interactive            # chat with the Python tutor
python PART4_Mini_Project/task6_stateful_chatbot.py --interactive    # chat with the support bot (/history /reset /exit)
python PART4_Mini_Project/task6_stateful_chatbot.py --small-memory   # demo of forgetting (4-message memory)
streamlit run PART4_Mini_Project/task6_streamlit_app.py              # optional UI
```

Tasks 1, 2, 3 and 4 (Parts A and B) show their main points **without any LLM**, using a clearly labelled simulated
model that records what it receives. Tasks 5 and 6 need the LLM and print a clear message if it is missing.

## Tasks

| Task | What it shows |
|---|---|
| 1 | The three message types as real objects, single prompt vs messages (with the LLM if available); written answers in `task1_chat_messages_answers.md`. |
| 2 | `ChatPromptTemplate` with `MessagesPlaceholder("history")`; the same template filled with 0, 2 and 4 history messages; a 3-turn conversation. |
| 3 | The history is a plain list; after every turn the user and AI messages are appended; the full list is sent every time (a table shows it growing 0, 2, 4, 6, 8). |
| 4 | `trim_by_count`, `trim_by_tokens`, `trim_history` (both), compared with LangChain's `trim_messages`; edge cases; a simulated-model run proving the request size stays bounded; with the LLM: recent follow-ups still work, the trimmed first message is forgotten, and a larger limit remembers it. |
| 5 | Tutor chatbot with the three follow-ups of the assignment (*Explain Python lists → Give an example → What about tuples?*), automatic keyword checks, a control run without history, and an interactive mode with streaming. |
| 6 | CineStream support bot: remembers name and order number, trims old messages, resolves "What is its rating?" with the movie of the previous question, uses facts from the CSV. CLI plus optional Streamlit UI. |
| 7 | Written answers in `task7_observations_insights.md`. |

### Design decisions

- **Trimming rules** (`history.py`): the newest messages are kept; a `SystemMessage` is never dropped; the history never
  starts with an orphaned AI reply, so complete question/answer pairs are kept. Token counts are approximate (about 4
  characters per token), so no tokenizer download is needed.
- **Two kinds of memory** (`chatbot.py`): `history` is what the model sees (bounded); `log` is the full transcript for
  display only and is never sent.
- **A lowered limit applies immediately** (e.g. the Streamlit slider): the history is trimmed before the next request.
- **Catalog lookup** (Task 6): movies are found by title in the customer's message; the last movie stays "in focus" so
  follow-up questions without a title still get the right facts. CineStream and its plans are fictional.

## Testing notes (honest)

The code was run end to end in a sandbox **without** a real OpenAI key or Ollama, against a local stand-in for the OpenAI
chat API that reads the history it is sent (including streaming), plus a headless test of the Streamlit page. This
verified the wiring: message history, trimming, bounded request size, follow-up handling, catalog lookup, the three CLI
modes, the Streamlit page (conversation, memory slider, new conversation) and the error messages (no key, wrong key,
Ollama not running). The trimming functions and the simulated-model parts are verified with their real output. Real
answer quality of a real model was **not** measured: the PASS/FAIL checks in Tasks 4 and 5 are keyword checks and can differ
with your model.

## Troubleshooting

- **OPENAI_API_KEY is not set** → create `.env` from `.env.example` (or use `LLM_PROVIDER=ollama`).
- **Model not found / temperature error** → set `OPENAI_CHAT_MODEL` to a model your account can use; leave `OPENAI_TEMPERATURE` empty.
- **Ollama: cannot reach / model not pulled** → start Ollama and run `ollama pull llama3`.
- **The bot forgot something** → the limit trimmed it; raise `MAX_HISTORY_MESSAGES` / `MAX_HISTORY_TOKENS` (cost and speed grow with it).
