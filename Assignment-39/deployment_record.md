# Deployment record – GenAI Movie Assistant (fill this in after you deploy)

| | Streamlit Community Cloud | Hugging Face Spaces |
|---|---|---|
| Deployed on (date) | | |
| GitHub repository / Space id | | |
| Live URL | | |
| LLM provider shown in *About this app* | demo / OpenAI / Hugging Face | demo / OpenAI / Hugging Face |
| `task*_test_live_url.py` result | all OK / warnings / failed | all OK / warnings / failed |
| Screenshot file | `live_url_streamlit_cloud.png` | `live_url_hugging_face.png` |
| Time from push to a working app | | |
| Problems and how I fixed them | | |

## Manual test checklist (both URLs)
- [ ] the page opens without signing in (public)
- [ ] the sidebar says *Running on: Streamlit Community Cloud* / *Hugging Face Spaces*
- [ ] pressing an example fills the question box; **Recommend** returns movies
- [ ] with a secret set: an AI-written recommendation appears; without: the demo-mode message
- [ ] a filter that matches nothing shows the "loosen them" message; an empty question shows a warning
- [ ] the app opens on a phone
- [ ] no API key is visible anywhere (page, logs, repository)
