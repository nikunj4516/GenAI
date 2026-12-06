"""
models.py - talks to the local Ollama server and creates the CodeLlama chat model.

    server_info()      -> (True, {"version": ..., "models": [...], "running": [...]}) or (False, "reason")
    check_model()      -> raises ModelNotConfigured with instructions when CodeLlama cannot be used
    is_available()     -> (True, "") or (False, reason)
    get_chat_model()   -> LangChain ChatOllama for config.OLLAMA_MODEL
    explain_error(e)   -> a short message that says what to check
"""

import json
import os
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings


class ModelNotConfigured(Exception):
    """Ollama or the CodeLlama model is not ready to be used."""


INSTALL_HELP = (
    "  -> Install Ollama from https://ollama.com/download (macOS / Windows installer, Linux: curl -fsSL https://ollama.com/install.sh | sh),\n"
    "     start it (the app, or `ollama serve`), then pull the model:  ollama pull " + config.OLLAMA_MODEL
)


def _get(path, timeout=5):
    with urllib.request.urlopen(f"{config.OLLAMA_BASE_URL}{path}", timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def server_info():
    """(True, info) when the Ollama server answers, else (False, reason).

    info = {"version": str, "models": [installed model names], "running": [names currently loaded in memory]}"""
    try:
        tags = _get("/api/tags")
    except (urllib.error.URLError, OSError, ValueError):
        return False, f"Cannot reach the Ollama server at {config.OLLAMA_BASE_URL}.\n{INSTALL_HELP}"
    info = {"models": [m.get("name", "") for m in tags.get("models", [])], "version": "unknown", "running": []}
    try:
        info["version"] = _get("/api/version").get("version", "unknown")
    except (urllib.error.URLError, OSError, ValueError):
        pass
    try:
        info["running"] = [m.get("name", "") for m in _get("/api/ps").get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return True, info


def is_installed(name, installed):
    """True when `name` is among the installed models ('codellama' means 'codellama:latest')."""
    wanted = name if ":" in name else name + ":latest"
    return wanted in installed


def check_model():
    """Raise ModelNotConfigured (with instructions) when CodeLlama cannot be used."""
    ok, info = server_info()
    if not ok:
        raise ModelNotConfigured(info)
    if not is_installed(config.OLLAMA_MODEL, info["models"]):
        have = ", ".join(info["models"]) or "none"
        raise ModelNotConfigured(
            f"The model '{config.OLLAMA_MODEL}' has not been pulled (you have: {have}).\n"
            f"  -> Run:  ollama pull {config.OLLAMA_MODEL}"
        )


def is_available():
    """(True, '') or (False, reason)."""
    try:
        check_model()
        return True, ""
    except ModelNotConfigured as error:
        return False, str(error)


def get_chat_model(temperature=None, check=True):
    """The LangChain chat model for CodeLlama. `check=False` skips the server check (used when it was just done)."""
    if check:
        check_model()
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.OLLAMA_TEMPERATURE if temperature is None else temperature,
        num_ctx=config.OLLAMA_NUM_CTX,
        num_predict=config.OLLAMA_MAX_TOKENS,
        client_kwargs={"timeout": config.OLLAMA_TIMEOUT},
    )


def explain_error(error):
    """Turn an exception into a short message that says what to check."""
    name, text = type(error).__name__, str(error)
    low = text.lower()
    if name == "ResponseError" and ("not found" in low or "pull" in low):
        hint = f"Ollama does not have the model. Run:  ollama pull {config.OLLAMA_MODEL}"
    elif name == "ResponseError":
        hint = "Ollama rejected the request. Check the model name (ollama list) and that there is enough free memory."
    elif "timed out" in low or name.endswith("Timeout"):
        hint = "The model took too long. A 7B model on a CPU can be slow: try a shorter input, or set OLLAMA_MAX_TOKENS lower in .env."
    elif name.endswith(("ConnectError", "ConnectionError")) or "connection" in low:
        hint = "Could not reach Ollama. Start it (the app, or `ollama serve`)."
    else:
        hint = "See the error above."
    return f"The model request failed ({name}): {text[:300]}\n  -> {hint}"


def fail(message):
    """Print a clear message and stop the current task (run_all.py continues with the next one)."""
    print("\n" + message)
    sys.exit(1)


def answer_text(message):
    """The text of a chat model answer."""
    content = getattr(message, "content", message)
    return content if isinstance(content, str) else str(content)
