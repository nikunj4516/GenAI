"""
models.py - creates the chat models and explains problems in plain words.

    get_chat_model("openai")  -> ChatOpenAI   (needs OPENAI_API_KEY)
    get_chat_model("ollama")  -> ChatOllama   (needs Ollama running and `ollama pull llama3`)
    check_model("openai")     -> raises ModelNotConfigured with instructions when the model cannot be used

The API key is read from the environment only (.env file); it is never printed.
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
    """The chosen model is not ready to be used."""


def label(model_type):
    """Short text such as 'openai / gpt-6-luna'."""
    return f"openai / {config.OPENAI_CHAT_MODEL}" if model_type == "openai" else f"ollama / {config.OLLAMA_MODEL}"


def ollama_models():
    """Names of the models installed in Ollama. Raises ModelNotConfigured when the server cannot be reached."""
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5) as response:
            return [m["name"] for m in json.loads(response.read().decode("utf-8")).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        raise ModelNotConfigured(
            f"Cannot reach the Ollama server at {config.OLLAMA_BASE_URL}.\n"
            "  -> Install Ollama (https://ollama.com/download) and start it (the app, or `ollama serve`)."
        )


def check_model(model_type):
    """Raise ModelNotConfigured (with instructions) when the model cannot be used."""
    if model_type == "openai":
        key = os.getenv("OPENAI_API_KEY", "")
        if not key or key == "your-openai-api-key-here":
            raise ModelNotConfigured(
                "OPENAI_API_KEY is not set.\n"
                "  -> Copy '.env.example' to '.env' and paste your key after OPENAI_API_KEY="
            )
    elif model_type == "ollama":
        installed = ollama_models()
        name = config.OLLAMA_MODEL
        if (name if ":" in name else name + ":latest") not in installed:
            raise ModelNotConfigured(
                f"The Ollama model '{name}' has not been pulled (you have: {', '.join(installed) or 'none'}).\n"
                f"  -> Run:  ollama pull {name}"
            )
    else:
        raise ModelNotConfigured(f"model_type must be one of {config.MODEL_TYPES} (got '{model_type}').")


def is_available(model_type):
    """(True, '') or (False, reason)."""
    try:
        check_model(model_type)
        return True, ""
    except ModelNotConfigured as error:
        return False, str(error)


def get_chat_model(model_type="openai", **overrides):
    """The LangChain chat model for 'openai' or 'ollama'."""
    check_model(model_type)
    if model_type == "ollama":
        from langchain_ollama import ChatOllama

        settings = {"model": config.OLLAMA_MODEL, "base_url": config.OLLAMA_BASE_URL,
                    "temperature": config.OLLAMA_TEMPERATURE, "client_kwargs": {"timeout": 300}}
        settings.update(overrides)
        return ChatOllama(**settings)

    from langchain_openai import ChatOpenAI

    settings = {"model": config.OPENAI_CHAT_MODEL, "timeout": 90, "max_retries": 2}
    if config.OPENAI_TEMPERATURE is not None:          # some newer models only accept their default temperature
        settings["temperature"] = float(config.OPENAI_TEMPERATURE)
    settings.update(overrides)
    return ChatOpenAI(**settings)


def explain_error(error):
    """Turn an exception into a short message that says what to check."""
    name, text = type(error).__name__, str(error)
    if name.endswith("AuthenticationError"):
        hint = "The API key was rejected. Check OPENAI_API_KEY in your .env file."
    elif name.endswith("NotFoundError"):
        hint = "The model was not found for your account. Change OPENAI_CHAT_MODEL in .env."
    elif name.endswith("RateLimitError"):
        hint = "Rate limit or no credit left. Check billing at https://platform.openai.com/."
    elif name.endswith("BadRequestError") and "temperature" in text.lower():
        hint = "This model does not accept a custom temperature. Leave OPENAI_TEMPERATURE empty in .env."
    elif name.endswith(("APIConnectionError", "APITimeoutError", "ConnectError", "ConnectionError")):
        hint = "Could not reach the model server. Check your internet connection (or that Ollama is running)."
    elif name == "ResponseError":
        hint = "Ollama rejected the request. Is the model pulled?  (ollama list)"
    else:
        hint = "See the error above."
    return f"The model request failed ({name}): {text[:300]}\n  -> {hint}"


def fail(message):
    """Print a clear message and stop the current task (run_all.py continues with the next one)."""
    print("\n" + message)
    sys.exit(1)
