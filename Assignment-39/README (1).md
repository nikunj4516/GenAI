# GenAI Assignment 39 – Deployment of a GenAI App (Streamlit Community Cloud + Hugging Face Spaces)

The app is the **GenAI Movie Assistant** (`deploy_app/`): you describe the movie you feel like watching, the app searches
`Movie_recommendation.csv` and an LLM (OpenAI or Hugging Face Inference) writes a recommendation **using only the movies found**. With no key it
runs in demo mode, so the live URL works even before you add a secret. Around it are the scripts and guides for both deployments.

> **What I could and could not do.** A deployment needs your GitHub, Streamlit and Hugging Face accounts, so **I did not deploy anything and there is no live URL in
> this package** – you create the two apps with the steps below (about 15 minutes each). Everything that can be prepared, checked and tested before that is done and tested.

## Folder structure

```
GenAI_Task(39)Nikunj/
├── deploy_app/                              THE APP - this folder's content is the root of the GitHub repo / the Space
│   ├── app.py                               Streamlit entry point                     (Task 1: app.py)
│   ├── requirements.txt                     packages installed by the platform        (Task 1: requirements.txt)
│   ├── README.md                            Spaces configuration block + description  (Task 2: configure README.md)
│   ├── movie_assistant.py                   search, prompt, LLM call, error handling
│   ├── data/Movie_recommendation.csv        the movie database
│   ├── .streamlit/config.toml  secrets.toml.example     settings; which secrets exist (the real secrets.toml is never committed)
│   └── .gitignore
├── PART1_Streamlit_Cloud/                   Task 1
│   ├── task1_prepare_streamlit_cloud.py     checks the project, exports a clean repo folder, prints the git commands
│   ├── task1_deployment_steps.md            click-by-click: GitHub -> Streamlit Cloud -> secrets -> troubleshooting
│   └── task1_test_live_url.py               tests the live URL (HTTP, health check, optional browser screenshot, --local rehearsal)
├── PART2_HuggingFace_Spaces/                Task 2
│   ├── task2_prepare_hf_space.py            validates the Space README block, --export, --sdk docker variant, --upload (your token)
│   ├── task2_deployment_steps.md            create the Space, upload or Git, configure README.md, secrets, troubleshooting
│   └── task2_test_live_url.py               asks the Hub for the Space stage, then tests the .hf.space address
├── PART3_Platform_Comparison/
│   └── task3_platform_comparison.md         Task 3: Streamlit Cloud vs Hugging Face Spaces, pros/cons, when to use which (with sources)
├── deploy_tools.py                          shared checks (preflight, front matter, live URL, Space stage)
├── deployment_record.md                     fill in your URLs, results and the manual test checklist after deploying
├── run_all.py                               runs every check that needs no account
└── README.md
```

## Quick path

```bash
pip install -r deploy_app/requirements.txt                       # once (a virtual environment is recommended)
streamlit run deploy_app/app.py                                  # try it locally first (demo mode without a key)
python run_all.py                                                # all checks that need no account

# Task 1 - Streamlit Community Cloud
python PART1_Streamlit_Cloud/task1_prepare_streamlit_cloud.py --export ../genai-movie-assistant     # then git push + share.streamlit.io
python PART1_Streamlit_Cloud/task1_test_live_url.py https://<your-app>.streamlit.app --browser

# Task 2 - Hugging Face Spaces
python PART2_HuggingFace_Spaces/task2_prepare_hf_space.py --upload <you>/genai-movie-assistant --secret OPENAI_API_KEY   # or upload by hand
python PART2_HuggingFace_Spaces/task2_test_live_url.py --space <you>/genai-movie-assistant --wait 600 --browser
```
Details, screenshots to take and troubleshooting tables: the two `*_deployment_steps.md` files. `--upload` is the only command that sends anything, it asks for confirmation, and
you give it your own token.

## Secrets and cost
* Keys live **only** in the platform's secrets (Streamlit: *Settings → Secrets*; Spaces: *Settings → Variables and secrets*) – never in a file. The preflight fails if a key-like string is found in any file or if `.gitignore` does not protect `.env` and `.streamlit/secrets.toml`.
* The app never prints a key: error messages are cleaned (tested).
* A public app spends your credit, so each visit is limited to 15 questions (`MAX_REQUESTS_PER_SESSION`) with a 3-second pause, and input is limited to 300 characters. Without a key nothing is spent.

## Hugging Face free Spaces – important
Documentation and community reports from 2026 disagree about what a free account may create (see the note at the top of `task2_deployment_steps.md` and Task 3). Open
<https://huggingface.co/new-space> before you start. The package supports both a **Streamlit-SDK Space** and a **Docker Space** (`--sdk docker`). If Hugging Face
refuses both on your free account, deploy Part 1 and write the refusal into `deployment_record.md`.

## Testing notes (honest)
**Verified in my sandbox:** the app in demo mode, with OpenAI and with Hugging Face (against local stand-in servers that return fixed answers), a rejected key (the key does not appear
in the message), example buttons, empty input, the per-visit limit, a no-match filter (Streamlit's `AppTest`, also under Streamlit 1.44.1), a real `streamlit run` with a Playwright
screenshot; the preflight and export; the Spaces README validation for both SDKs; the upload code against a mocked `HfApi` (the secret value is never printed); the live-URL tests against a
local server and a stand-in Hub API (RUNNING, BUILDING, BUILD_ERROR, not found, unreachable, bad address).

**Not verified (cannot be from here):** a real build on Streamlit Community Cloud or Hugging Face Spaces (package installation there, the Python version they pick, whether
`sdk_version: 1.44.1` is accepted – it is taken from an existing Space's README, so change it if the Space reports CONFIG_ERROR), a real push or upload, the Docker image (no Docker daemon
here, so the `Dockerfile` was only written, not built), real OpenAI / Hugging Face answers (the default models `gpt-6-luna` and `Qwen/Qwen2.5-7B-Instruct` are not confirmed to be available to your
account – change `OPENAI_MODEL` / `HF_MODEL` in the secrets), and how the live-URL tests behave against the real platform pages (a sleeping or private app shows a platform page; the checks warn, but
this was not seen live). The resource and sleep figures in Task 3 are the documentation's, with dates.

## Troubleshooting
* **Preflight says [FAIL]** – the line says what to fix; run it again.
* **`ModuleNotFoundError: streamlit` when testing** – `pip install -r deploy_app/requirements.txt`.
* **`--browser` skipped** – `pip install playwright && playwright install chromium`.
* **Demo mode although a key is set** – the secret name must be exactly `OPENAI_API_KEY` or `HF_TOKEN`; reboot/restart the app after changing secrets.
