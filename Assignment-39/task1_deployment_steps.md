# Task 1 – Deployment on Streamlit Community Cloud (step by step)

Streamlit Community Cloud runs an app straight from a **GitHub repository**. Every step that needs your accounts is yours to do;
the scripts in this folder prepare and check everything around them.

## 1. Push the project to GitHub
1. `python PART1_Streamlit_Cloud/task1_prepare_streamlit_cloud.py --export ../genai-movie-assistant`
   – checks the app (`app.py`, `requirements.txt`, data file, no secrets, the app starts) and copies the clean files to a new folder.
2. Create an **empty** repository on <https://github.com/new> (public is simplest; private repos need an extra GitHub permission for Community Cloud).
3. In the exported folder:
   ```bash
   git init && git add . && git status        # no .env, no .streamlit/secrets.toml in this list!
   git commit -m "GenAI Movie Assistant"
   git branch -M main
   git remote add origin https://github.com/<your-username>/genai-movie-assistant.git
   git push -u origin main
   ```
   The repository root must contain `app.py`, `requirements.txt` and `data/Movie_recommendation.csv` (Task 1 asks for `requirements.txt` and `app.py`).

## 2. What `requirements.txt` and `app.py` contain
* `requirements.txt` – `streamlit`, `pandas`, `langchain-openai`, `huggingface_hub`: only what the app imports. The platform installs these when it builds.
* `app.py` – the Streamlit entry point. It imports `movie_assistant.py` (logic) and reads the secrets from `st.secrets` / environment variables.

## 3. Deploy
1. Open <https://share.streamlit.io>, sign in with GitHub and allow access to your repository.
2. **Create app** → *Deploy a public app from GitHub*:
   * Repository: `<your-username>/genai-movie-assistant` · Branch: `main` · Main file path: `app.py`
   * *App URL*: choose a name → your address will be `https://<name>.streamlit.app`
   * *Advanced settings*: Python version 3.11 or 3.12; **Secrets**:
     ```toml
     OPENAI_API_KEY = "sk-..."          # or:  HF_TOKEN = "hf_..."
     ```
     Secrets are optional: without them the app runs in demo mode (it shows the matching movies, no AI-written text).
3. Press **Deploy**. The first build installs the packages (about 1–3 minutes). Open **Manage app** (bottom right) to watch the logs.

## 4. Test the live URL
```bash
python PART1_Streamlit_Cloud/task1_test_live_url.py https://<name>.streamlit.app --browser
```
It checks HTTP 200, the Streamlit health check `/_stcore/health`, the response time and (with `--browser`, needs `pip install playwright && playwright install chromium`)
opens the page in a real browser, waits for the title and saves `live_url_streamlit_cloud.png` – a screenshot for your submission.
Then test **by hand**: press an example, ask a question, change a filter, open the link on your phone, check that *About this app* says
"Running on: Streamlit Community Cloud" (detected from the path the platform runs the code in), and with a key set that the answer is AI-written.

Write the URL into `deployment_record.md`.

## If something goes wrong
| Symptom | Likely cause and fix |
|---|---|
| Build fails: "No matching distribution" | a package name in `requirements.txt` is wrong; fix, commit, push (the app redeploys on every push) |
| "ModuleNotFoundError" in the logs | the package is missing from `requirements.txt` |
| "movie database not found" | `data/Movie_recommendation.csv` was not committed (check `git status`; is it ignored?) |
| Demo mode although you set a key | the secret name is wrong (it must be exactly `OPENAI_API_KEY` or `HF_TOKEN`), or `LLM_PROVIDER` is set to `none` – edit under *Settings → Secrets* and reboot |
| "The AI answer failed (...AuthenticationError)" | the key was rejected – paste it again without quotes inside quotes |
| The link asks you to sign in | the app is private: *Share* → make it public |
| First visit shows "get this app back up" | the app slept after a period without visitors; press the button |
