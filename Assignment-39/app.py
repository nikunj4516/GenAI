"""
app.py - GenAI Movie Assistant (the app that is deployed to Streamlit Community Cloud and Hugging Face Spaces).

Describe the movie you are in the mood for. The app finds matching movies in data/Movie_recommendation.csv and (when an LLM key
is configured) lets an LLM write the recommendation using ONLY those movies. Without any key it runs in demo mode.

Local run:  streamlit run app.py
Secrets:    see .streamlit/secrets.toml.example  (OPENAI_API_KEY, or HF_TOKEN)
"""

import os
import time

import streamlit as st

import movie_assistant as ma

st.set_page_config(page_title="GenAI Movie Assistant", page_icon="🎬", layout="wide")

SETTING_NAMES = ["LLM_PROVIDER", "OPENAI_API_KEY", "OPENAI_MODEL", "HF_TOKEN", "HF_MODEL", "HF_ENDPOINT_URL", "MAX_REQUESTS_PER_SESSION"]
COOLDOWN_SECONDS = 3
EXAMPLES = ["a funny animated movie for the whole family", "space adventure with aliens", "a heist or a crime thriller",
            "a romantic drama set during a war"]


def read_settings() -> dict:
    """Environment variables first (Hugging Face Spaces secrets), then Streamlit secrets (Community Cloud / secrets.toml)."""
    settings = {}
    for name in SETTING_NAMES:
        value = os.environ.get(name)
        if not value:
            try:
                value = st.secrets.get(name)
            except Exception:           # no secrets file on this machine: normal for a demo-mode run
                value = None
        settings[name] = str(value) if value else ""
    return settings


@st.cache_data(show_spinner="Loading the movie database...")
def get_movies():
    return ma.load_movies()


def set_example(text):
    st.session_state.query = text


settings = read_settings()
provider = ma.resolve_provider(settings)
try:
    max_requests = int(settings["MAX_REQUESTS_PER_SESSION"] or 15)
except ValueError:
    max_requests = 15
st.session_state.setdefault("requests", 0)
st.session_state.setdefault("last_request", 0.0)
st.session_state.setdefault("query", "")

try:
    movies = get_movies()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

# ------------------------------------------------------------------ sidebar
platform, detail = ma.detect_platform()
with st.sidebar:
    st.header("Filters")
    genres = st.multiselect("Genres (any of)", ma.all_genres(movies))
    min_rating = st.slider("Minimum rating", 0.0, 10.0, 6.0, 0.5)
    min_votes = st.slider("Minimum number of votes", 0, 5000, 200, 50)
    years = st.slider("Release year", 1950, 2017, (1980, 2017))
    st.divider()
    st.subheader("About this app")
    st.caption(f"Running on: **{platform}**" + (f" ({detail})" if detail else ""))
    label = {"openai": "OpenAI", "huggingface": "Hugging Face Inference", "none": "demo mode (no LLM key configured)"}[provider]
    st.caption(f"AI answers: **{label}**")
    st.caption(f"{len(movies):,} movies in the database - limit {max_requests} questions per visit.")

# ------------------------------------------------------------------ main
st.title("🎬 GenAI Movie Assistant")
st.write("Tell me what you feel like watching. I search the movie database and recommend from what I find.")
if provider == "none":
    st.info("Demo mode: no LLM key is configured, so you see the matching movies without an AI-written recommendation. "
            "Add `OPENAI_API_KEY` or `HF_TOKEN` in the app's secrets to switch the AI answer on.")

columns = st.columns(len(EXAMPLES))
for column, example in zip(columns, EXAMPLES):
    column.button(example, on_click=set_example, args=(example,), use_container_width=True)

with st.form("ask"):
    st.text_input("What kind of movie do you want?", key="query", max_chars=ma.MAX_QUERY_CHARS,
                  placeholder="for example: a thriller about a heist")
    submitted = st.form_submit_button("Recommend", type="primary")

if submitted:
    query = st.session_state.query.strip()
    now = time.time()
    if not query:
        st.warning("Please describe the movie you want, or press one of the examples.")
    elif st.session_state.requests >= max_requests:
        st.warning(f"You have used the {max_requests} questions allowed per visit. Reload the page to start again.")
    elif now - st.session_state.last_request < COOLDOWN_SECONDS:
        st.warning("Please wait a few seconds between questions.")
    else:
        st.session_state.requests += 1
        st.session_state.last_request = now
        rows, note = ma.search(movies, query, genres, min_rating, min_votes, years)
        if note:
            st.caption(note)
        if rows.empty:
            st.warning(note or "No movies found.")
        else:
            if provider != "none":
                with st.chat_message("assistant"):
                    try:
                        with st.spinner("Writing your recommendation..."):
                            st.markdown(ma.ask_llm(provider, ma.build_messages(query, rows), settings))
                    except Exception as error:          # noqa: BLE001 - shown without secrets
                        st.error(ma.explain_error(error, settings))
            st.subheader("Movies found in the database")
            for _, row in rows.iterrows():
                with st.expander(f"{row['title']} ({row['year'] or '?'}) - {row['vote_average']:.1f}/10", expanded=provider == "none"):
                    st.write(row["overview"] or "No description.")
                    st.caption(f"Genres: {', '.join(row['genre_list']) or 'n/a'} - votes: {row['vote_count']:,}"
                               + (f" - runtime: {int(row['runtime'])} min" if row["runtime"] == row["runtime"] and row["runtime"] else ""))
