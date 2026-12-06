# GenAI Assignment 36 – HuggingFace Integration with LangChain

Open-source HuggingFace models instead of a closed API, used through LangChain: first on their own, then inside LangChain
chains, then with a `ChatPromptTemplate` (system + human messages) compared with a normal `PromptTemplate`.

| Model | How it runs | Used for |
|---|---|---|
| `google/flan-t5-base` (250M) | **locally**, `HuggingFacePipeline` (text2text) | Parts 1–3, a plain LLM |
| `Qwen/Qwen2.5-0.5B-Instruct` (0.5B) | **locally**, `HuggingFacePipeline` / `ChatHuggingFace` | Part 3, a small *chat* model with a chat template |
| `mistralai/Mistral-7B-Instruct-v0.3` (7B) | **HuggingFace Inference API**, `HuggingFaceEndpoint` + `ChatHuggingFace` | optional – needs `HF_TOKEN` |

Everything works with the two local models and **no token and no GPU**. The Mistral parts are extra: they run when `HF_TOKEN`
is set and are skipped with an explanation otherwise (7B parameters need about 14 GB, too much for most laptops).
Prompts use the movies of `data/Movie_recommendation.csv` (Avatar, Inception, Titanic, Toy Story, The Matrix).

## Folder structure

```
GenAI_Task(36)Nikunj/
├── data/Movie_recommendation.csv
├── PART1_HuggingFace_Basics/                       Getting Started with HuggingFace Models
│   ├── task1_load_huggingface_model.py             Task 1  – load flan-t5-base (local) and check Mistral-7B-Instruct (remote)
│   ├── task2_generate_simple_prompt.py             Task 2  – answer a simple prompt: pipeline, step by step, remote
│   ├── task3_observe_output_quality.py             Task 3  – 8 prompts, printed answers + simple quality facts
│   └── task3_observation_notes.md                  Task 3  – what is generally known about the two models (to check against your run)
├── PART2_LangChain_Integration/                    HuggingFace with LangChain
│   ├── task4_langchain_huggingface_wrappers.py     Task 4  – HuggingFacePipeline, HuggingFaceEndpoint, ChatHuggingFace
│   ├── task5_replace_openai_with_huggingface.py    Task 5  – the same chain with OpenAI and with HuggingFace (+ classic LLMChain)
│   └── task6_test_multiple_prompts.py              Task 6  – 9 different prompts through the HuggingFace chain
├── PART3_Chat_Prompt_Template/                     Chat Prompt Template with HuggingFace
│   ├── task7_create_chat_prompt_template.py        Task 7  – create a ChatPromptTemplate, inspect it (no model)
│   ├── task8_system_and_human_messages.py          Task 8  – system + human messages: 4 ways, partial values, missing values (no model)
│   ├── task9_generate_with_chat_template.py        Task 9  – generate with ChatHuggingFace (+ plain LLM, + Mistral)
│   ├── task10_compare_chat_vs_normal_prompt.py     Task 10 – ChatPromptTemplate vs PromptTemplate on the same models
│   └── task10_comparison_notes.md                  Task 10 – the design difference explained
├── config.py  hf_models.py  chains.py  movies.py  quality.py        (shared code)
├── run_all.py   requirements.txt   .env.example   .gitignore
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate   (a fresh environment avoids version clashes)
pip install -r requirements.txt
cp .env.example .env                                   # only needed for the optional Mistral / OpenAI parts
```
* **First run:** the two local models (about 1 GB each) are downloaded from the HuggingFace Hub once and cached; later runs start in seconds.
* **Mistral (optional):** create a free token at <https://huggingface.co/settings/tokens> and put it after `HF_TOKEN=` in `.env`.
  Whether a model is available through the free Inference API changes over time: Task 1 asks the Hub ("served" / "not served").
  If Mistral-7B-Instruct is not served, set `HF_REMOTE_MODEL` in `.env` to another model that shows an *Inference Providers* box on its Hub page,
  or point `HF_ENDPOINT_URL` at your own Inference Endpoint.
* **OpenAI (optional):** only Task 5 uses it, to show the "before" side of the replacement. Without `OPENAI_API_KEY` that part is skipped.
* `requirements.txt` pins `transformers<5` on purpose: transformers 5 removed the `text2text-generation` pipeline that flan-t5 needs
  (the code stops with this exact advice if it meets such a version).

## Running

```bash
python run_all.py                                                           # Tasks 1-10 in order
python PART1_HuggingFace_Basics/task1_load_huggingface_model.py            # or any single task
```
Tasks 7 and 8 need no model at all.

## The key idea of Task 5 – replacing OpenAI

```python
def question_chain(llm):
    prompt = PromptTemplate.from_template("Answer the question briefly.\n\n{question}")
    return prompt | llm | StrOutputParser()

question_chain(ChatOpenAI(model="gpt-6-luna"))                              # before
question_chain(HuggingFacePipeline.from_model_id("google/flan-t5-base", task="text2text-generation"))   # after - nothing else changes
```

## Design notes
* **Why two local models?** flan-t5 is not a chat model (no chat template), so it cannot be wrapped by `ChatHuggingFace`. Qwen2.5-0.5B-Instruct is a
  small chat model that can, which is what makes the `ChatPromptTemplate` comparison in Task 10 meaningful on a normal computer.
* **Greedy decoding** (`do_sample=False`) everywhere, so a run can be repeated and the prompt shapes are compared fairly.
* **What the quality numbers are:** word count, time, and flags for an empty answer, a copied prompt, repetition and a missing expected word
  (only for prompts with a known answer, e.g. the genres written in the CSV). They catch obvious problems only; they never replace reading the answers.
* **Remote models use the chat interface** (`ChatHuggingFace`), because the Inference Providers mostly serve chat-style endpoints.

## Testing notes (honest)
The sandbox this was built in cannot reach huggingface.co and has no GPU, so **the real models were never downloaded or run here**. What was verified:
all ten task files run end to end with **tiny random-weight models of the same classes** (a T5 encoder-decoder and a Llama-style chat model with
a chat template, built offline) through the real `HuggingFacePipeline`, `ChatHuggingFace`, `HuggingFaceEndpoint`, `ChatPromptTemplate`, `LLMChain`
and `transformers` code, with `transformers 4.57`; the remote path against a local stand-in server (it confirmed that the system and human messages
arrive as two separate messages, and that a plain `PromptTemplate` arrives as one); and the error messages (rejected token, unreachable endpoint,
wrong model name, missing CSV, placeholder token ignored, transformers 5 detected). The tiny models answer with nonsense words by design, so
**the quality of flan-t5-base, Qwen and Mistral, the real download, the GPU path and Mistral's availability on the free Inference API are untested.**
"No flag" in a table here only means the code ran, not that an answer was good.

## Troubleshooting
* **`transformers ... no longer has the 'text2text-generation' pipeline`** → `pip install "transformers<5"` (see Setup).
* **Download fails / `Could not load the model`** → check your internet connection and the model name in `.env`; to fetch it in advance: `huggingface-cli download google/flan-t5-base`.
* **`Remote model skipped: HF_TOKEN is not set`** → expected without a token; everything else still runs.
* **401 / "token was rejected"** → create a token that can *make calls to Inference Providers*. **404 / not supported** → the model is not served; change `HF_REMOTE_MODEL`.
* **`ImportError: sentencepiece`** (some T5 setups) → `pip install sentencepiece`.
* **Slow on CPU** → lower `HF_MAX_NEW_TOKENS` in `.env`; the Qwen model runs a few seconds per answer on a normal CPU.
* **pip warns about `sentence-transformers` or `huggingface-hub`** → you installed into an environment used for another assignment; use the fresh virtual environment above.
