"""
models.py - creates the chat model (LLM) that drives the summarizer, and explains problems in plain words.

    get_llm()         -> ChatOpenAI | ChatOllama | ChatGroq      (chosen by LLM_PROVIDER in .env)
    provider_label()  -> short text such as "openai / gpt-6-luna"

If the provider is not ready (no key, Ollama not running, model not pulled) ModelNotConfigured is raised with a
message that says how to fix it. Keys are read from the environment only and never printed.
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
    """The chosen provider is not ready to be used."""


def provider_label():
    model = {"openai": config.OPENAI_CHAT_MODEL, "ollama": config.OLLAMA_MODEL, "groq": config.GROQ_MODEL}.get(config.LLM_PROVIDER, "?")
    return f"{config.LLM_PROVIDER} / {model}"


def _need_key(name, extra=""):
    key = os.getenv(name, "")
    if not key or key.startswith("your-"):
        raise ModelNotConfigured(f"{name} is not set.\n  -> Copy '.env.example' to '.env' and paste your key after {name}=" + extra)


def check_provider():
    """Raise ModelNotConfigured (with instructions) when the provider cannot be used."""
    if config.LLM_PROVIDER == "openai":
        _need_key("OPENAI_API_KEY", "\n     (or use the free local option: set LLM_PROVIDER=ollama in .env)")
    elif config.LLM_PROVIDER == "groq":
        _need_key("GROQ_API_KEY")
    elif config.LLM_PROVIDER == "ollama":
        try:
            with urllib.request.urlopen(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5) as response:
                installed = [m["name"] for m in json.loads(response.read().decode("utf-8")).get("models", [])]
        except (urllib.error.URLError, OSError, ValueError):
            raise ModelNotConfigured(
                f"Cannot reach the Ollama server at {config.OLLAMA_BASE_URL}.\n"
                "  -> Install Ollama (https://ollama.com/download) and start it (the app, or `ollama serve`)."
            )
        name = config.OLLAMA_MODEL
        if (name if ":" in name else name + ":latest") not in installed:
            raise ModelNotConfigured(
                f"The Ollama model '{name}' has not been pulled (you have: {', '.join(installed) or 'none'}).\n"
                f"  -> Run:  ollama pull {name}"
            )
    else:
        raise ModelNotConfigured(f"LLM_PROVIDER must be 'openai', 'ollama' or 'groq' (it is '{config.LLM_PROVIDER}').")


def _approx_tokens(model_class):
    """Subclass that counts tokens as characters / 4 (a good average for English text).

    LangChain's summarize chains count tokens to decide whether summaries still fit into one prompt. The default
    counters download a tokenizer from the internet the first time (tiktoken / Hugging Face), which would fail for an
    offline Ollama setup. This local estimate needs no download."""

    class ApproxTokens(model_class):
        def get_num_tokens(self, text):
            return len(text) // 4 + 1

        def get_num_tokens_from_messages(self, messages, tools=None):
            return sum(len(str(m.content)) // 4 + 4 for m in messages)

    ApproxTokens.__name__ = model_class.__name__
    return ApproxTokens


def get_llm(**overrides):
    """The chat model used by the summarizer."""
    check_provider()
    if config.LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        settings = {"model": config.OLLAMA_MODEL, "base_url": config.OLLAMA_BASE_URL, "temperature": 0.0,
                    "num_ctx": config.OLLAMA_NUM_CTX, "client_kwargs": {"timeout": 600}}
        settings.update(overrides)
        return _approx_tokens(ChatOllama)(**settings)

    if config.LLM_PROVIDER == "groq":
        try:
            from langchain_groq import ChatGroq
        except ImportError:
            raise ModelNotConfigured("The package 'langchain-groq' is not installed.\n  -> Run:  pip install langchain-groq")
        settings = {"model": config.GROQ_MODEL, "temperature": 0.0, "max_retries": 2}
        if config.GROQ_API_BASE:
            settings["groq_api_base"] = config.GROQ_API_BASE
        settings.update(overrides)
        return _approx_tokens(ChatGroq)(**settings)

    from langchain_openai import ChatOpenAI

    settings = {"model": config.OPENAI_CHAT_MODEL, "timeout": 90, "max_retries": 2}
    if config.OPENAI_TEMPERATURE is not None:          # some newer models only accept their default temperature
        settings["temperature"] = float(config.OPENAI_TEMPERATURE)
    settings.update(overrides)
    return _approx_tokens(ChatOpenAI)(**settings)


def explain_error(error):
    """Turn an exception into a short message that says what to check."""
    name, text = type(error).__name__, str(error)
    if name.endswith("AuthenticationError"):
        hint = "The API key was rejected. Check the key in your .env file."
    elif name.endswith("NotFoundError"):
        hint = "The model was not found for your account. Change the model name in .env."
    elif name.endswith("RateLimitError"):
        hint = "Rate limit or no credit left. Check the billing page of your provider."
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


def fail_llm(error):
    fail(explain_error(error))
