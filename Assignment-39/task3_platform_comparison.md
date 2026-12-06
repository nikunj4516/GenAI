# Task 3 – Streamlit Community Cloud vs Hugging Face Spaces

*Facts come from the vendors' documentation and forum pages read on 5 December 2026 (listed at the bottom). Limits and plans on both
platforms change, so check the current pages before you decide. Statements marked (community) are user reports, not official.*

## 1. The two platforms in one line each
* **Streamlit Community Cloud** – a free service that runs a Streamlit app straight from a **GitHub repository**; every push redeploys.
* **Hugging Face Spaces** – hosting for ML demos inside the Hugging Face Hub; a Space is a **Git repository on the Hub** with a `README.md` configuration block, built as a Streamlit, Gradio, Docker or static app.

## 2. Comparison

| | Streamlit Community Cloud | Hugging Face Spaces |
|---|---|---|
| Made for | Streamlit apps only | any ML demo: Streamlit, Gradio, Docker, static |
| Where the code lives | your **GitHub** repository (public by default; private repos need an extra GitHub permission) | a **Hub Git repository** (upload, Git push or the `huggingface_hub` library) |
| Setup | pick repo + branch + main file; `requirements.txt` | create a Space, add `README.md` with `sdk`, `sdk_version`, `app_file`; `requirements.txt` |
| Redeploy | automatic on every `git push` | automatic on every commit to the Space |
| Secrets | *Settings → Secrets* (TOML, read with `st.secrets`) | *Settings → Variables and secrets* (environment variables); variables are public, secrets are not |
| Free resources | about 0.078–2 CPU cores, 690 MB–2.7 GB memory (documented February 2024, "may change without notice") | docs list *CPU Basic*: 2 vCPU, 16 GB RAM, 50 GB non-persistent disk |
| Sleeping | after **12 hours without traffic**; a visitor wakes it with a button | free hardware sleeps after a period of inactivity (the docs give no hours) |
| Free-tier conditions | free for public apps; hosted in the US | docs still list CPU Basic as free, **but** community reports from mid-2026 say Gradio/Docker Spaces on free accounts now require PRO and that the free *cpu-basic* quota is 0 for some new accounts (community, unconfirmed) |
| Good at | the fastest path from a repo to a public Streamlit link | models and datasets on the Hub, larger RAM, Docker for any stack, GPU upgrades, a visible ML community |
| Weak at | small resources, Streamlit only, GitHub required, sleeps after 12 h | free-tier rules in flux, no built-in GitHub link (as far as I know), only the Streamlit port 8501, extra README configuration |

## 3. Pros and cons

**Streamlit Community Cloud**
* **Pros:** simplest workflow (GitHub → Deploy); automatic redeploys; secrets UI; logs and reboot in *Manage app*; free; ideal for portfolios and coursework.
* **Cons:** small memory (a local LLM or a large model will not fit – this app calls an API instead); apps sleep after 12 hours; only Streamlit; needs GitHub and (for private repos) extra permission; settings overridden by the platform (for example `showErrorDetails`).

**Hugging Face Spaces**
* **Pros:** generous documented hardware (16 GB RAM) so larger models can run inside the app; Docker option for any stack; sits next to your models/datasets; easy to share with the ML community; paid GPU upgrades.
* **Cons:** free access has been changing (see the table); more configuration (README block, SDK version, ports); free Spaces sleep; secrets are environment variables, so you read them differently from `st.secrets` (the app handles both); build errors can be harder to read.

## 4. When to use which
* **Streamlit Community Cloud** – your project is a Streamlit app in GitHub, it calls an **API** (OpenAI, Hugging Face Inference) so it needs little RAM, and you want a public link in minutes: a course project, a portfolio demo, an internal prototype.
* **Hugging Face Spaces** – the demo is about an **open model or dataset** from the Hub, it needs more RAM than Community Cloud gives (a small model running inside the app), you want a Docker-based or non-Streamlit app, or you want it to appear on the Hub – **provided your account is allowed to run the Space type you need**.
* **Neither** – production traffic, authentication, guaranteed uptime or private data: use a cloud service (Cloud Run, ECS, Azure Container Apps), or a paid plan of either platform.

For this assignment's app (a Streamlit app that uses CSV data and an LLM API) both work; Community Cloud is the simpler first deployment, Spaces is the one to try second and to document honestly if the free tier refuses it.

## Sources
* [Streamlit Community Cloud – status and limitations](https://docs.streamlit.io/deploy/streamlit-community-cloud/status)
* [Streamlit Community Cloud – manage your app (sleep after 12 hours, resource limits)](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app.md)
* [Streamlit forum – apps sleep after 12 hours without traffic](https://discuss.streamlit.io/t/why-do-my-deployed-streamlit-apps-go-to-sleep-after-24-hours-and-how-can-i-prevent-it/123337)
* [Hugging Face – Spaces overview (hardware, sleeping, secrets, README block)](https://huggingface.co/docs/hub/en/spaces-overview)
* [Hugging Face – Streamlit Spaces](https://huggingface.co/docs/hub/en/spaces-sdks-streamlit)
* [Hugging Face forum – free Spaces changes, July–September 2026 (community)](https://discuss.huggingface.co/t/official-community-complaint-revert-free-cpu-basic-spaces-and-remove-anti-developer-sdk-restrictions/177703)
* [Hugging Face forum – free cpu-basic quota is 0 on new account (community)](https://discuss.huggingface.co/t/free-cpu-basic-quota-is-0-on-new-account/180764)
