# Task 2 – Deployment on Hugging Face Spaces (step by step)

> **Read this first – the rules for free Spaces changed in 2026.** Hugging Face's own docs still list *CPU Basic* (2 vCPU, 16 GB RAM) as free hardware and
> describe a *Streamlit* SDK, but one docs page lists only Gradio, Docker and Static for new Spaces, and community reports from mid-2026 say that free accounts
> are asked for a **PRO subscription** for some Space types and that the free *cpu-basic* quota is 0 for some new accounts. I could not check your account.
> Open <https://huggingface.co/new-space> first and see which SDKs and hardware it offers you. If *Streamlit* (or *Docker*) with *CPU basic* works, use it;
> if it demands PRO, use the evidence of Part 1 and write that finding down – it is a real answer to Task 3 as well.

## 1. Create a new Space (Streamlit type)
1. Go to <https://huggingface.co/new-space>, choose an owner and a name (for example `genai-movie-assistant`).
2. **SDK: Streamlit** (if it is not offered: choose **Docker → Blank** and use `--sdk docker` below). Hardware: *CPU basic*. Visibility: Public.
3. Create the Space. It starts as a Git repository with a default `README.md`.

## 2. Connect GitHub OR upload the files
Choose one:
* **A. Upload with the script** (needs a token with *Write* permission, <https://huggingface.co/settings/tokens>):
  ```bash
  export HF_TOKEN=hf_...            # Windows PowerShell:  $env:HF_TOKEN="hf_..."
  python PART2_HuggingFace_Spaces/task2_prepare_hf_space.py --upload <your-username>/genai-movie-assistant --secret OPENAI_API_KEY
  #   add  --sdk docker  for the Docker variant;  --secret needs the variable to exist on your computer
  ```
  It checks the project, creates the Space if needed, uploads the files and copies the secret. Nothing is sent without `--upload` (it asks you to type *yes*).
* **B. Upload in the browser:** run `... task2_prepare_hf_space.py --export ../space-files`, then in the Space: *Files → Add file → Upload files* → drag in the content of that folder.
* **C. Git:** `git clone https://huggingface.co/spaces/<your-username>/genai-movie-assistant`, copy the files in, `git add . && git commit && git push` (log in with a Write token as the password).
* **D. Connect GitHub:** as far as I know Spaces have no built-in live link to a GitHub repository (check the Space settings for a newer option); the usual way is a GitHub Action that pushes to the Space, or pushing to both remotes.

## 3. Configure README.md
The block at the top of `README.md` configures the Space (this is the file's first line, `---`):
```yaml
---
title: GenAI Movie Assistant
emoji: 🎬
colorFrom: red
colorTo: gray
sdk: streamlit
sdk_version: 1.44.1        # the Streamlit version the Space installs - must be a version Spaces supports
app_file: app.py           # the file that starts the app
pinned: false
---
```
`task2_prepare_hf_space.py` validates it (required fields, allowed colors, `app_file` exists, `sdk_version` format). **Check the `sdk_version`** against what the new-Space form
or the docs offer; if the Space reports a CONFIG_ERROR, change it to a supported version. For the Docker variant the block has `sdk: docker` and `app_port: 8501`
instead, and a `Dockerfile` is added (written by `--sdk docker`; I could not build it here because there is no Docker daemon in my sandbox).

**Secrets:** *Settings → Variables and secrets → New secret*: `OPENAI_API_KEY` (or `HF_TOKEN`). They arrive as environment variables, which the app reads first.
Never put a key in a file or in a *Variable* (variables are public).

## 4. Deploy and test
The Space builds when the files arrive (watch the **Logs** tab; the first build takes a few minutes). Then:
```bash
python PART2_HuggingFace_Spaces/task2_test_live_url.py --space <your-username>/genai-movie-assistant --wait 600 --browser
```
It asks the Hub for the Space stage (RUNNING / BUILDING / BUILD_ERROR / ...), explains what to do for each, then tests the address
`https://<owner>-<name>.hf.space` like Task 1 and saves `live_url_hugging_face.png`. By hand: ask a question, check that *About this app* says
"Running on: Hugging Face Spaces (<owner>/<name>)". Write the URL into `deployment_record.md`.

## If something goes wrong
| Stage / symptom | Fix |
|---|---|
| `CONFIG_ERROR` | the README.md block is wrong (run the prepare script), or `sdk_version` is not supported |
| `BUILD_ERROR` | read the Logs; usually a package in `requirements.txt` that cannot be installed |
| `RUNTIME_ERROR` | the app crashed on start; the Logs show the traceback (missing file? wrong secret name?) |
| `NO_APP_FILE` | `app_file` names a file that is not in the Space |
| `SLEEPING` / `PAUSED` | free Spaces sleep after inactivity; open the URL (or restart in *Settings*) |
| Create/upload refused: PRO / quota | see the note at the top; try the other SDK or use Streamlit Community Cloud |
| 401 / 403 on upload | the token has no Write permission |
| Demo mode although you set a secret | the secret name is wrong; add it again and restart the Space |
