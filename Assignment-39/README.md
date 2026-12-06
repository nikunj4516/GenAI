---
title: GenAI Movie Assistant
emoji: 🎬
colorFrom: red
colorTo: gray
sdk: streamlit
sdk_version: 1.44.1
app_file: app.py
pinned: false
short_description: Movie recommendations from a database plus an LLM
---

# 🎬 GenAI Movie Assistant

Describe the movie you feel like watching. The app searches `data/Movie_recommendation.csv` (4,800 movies) and, when an LLM key is
configured, an LLM writes the recommendation **using only the movies it found** - so it cannot invent titles. Without any key the app
runs in **demo mode** and shows the matching movies.

The block at the top of this file is the **Hugging Face Spaces configuration** (`sdk`, `sdk_version`, `app_file`). Streamlit Community
Cloud ignores it. Keep the file at the root of the repository.

## Files
| File | Purpose |
|---|---|
| `app.py` | the Streamlit app (entry point for both platforms) |
| `movie_assistant.py` | search, prompt, LLM call, error handling (no Streamlit inside) |
| `requirements.txt` | Python packages installed by the platform |
| `data/Movie_recommendation.csv` | the movie database |
| `.streamlit/config.toml` | Streamlit settings (no port override - Spaces needs the default) |
| `.streamlit/secrets.toml.example` | which secrets exist; the real `secrets.toml` is never committed |

## Secrets (set them on the platform, never in Git)
You need **one** of: `OPENAI_API_KEY` (optionally `OPENAI_MODEL`) or `HF_TOKEN` (optionally `HF_MODEL`, `HF_ENDPOINT_URL`).
* Streamlit Community Cloud: app → *Settings* → *Secrets* (TOML, same format as `.streamlit/secrets.toml.example`).
* Hugging Face Spaces: *Settings* → *Variables and secrets* → *New secret* (they become environment variables).
* Local: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.

A public app spends **your** API credit, so each visitor is limited to 15 questions per visit (`MAX_REQUESTS_PER_SESSION`) with a short pause between questions.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
