"""LLM factory (Groq through LangChain's ChatGroq)."""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from app import config


class LLMConfigError(RuntimeError):
    """Raised when the LLM cannot be created (for example a missing API key)."""


def get_llm(temperature: float | None = None) -> BaseChatModel:
    if not config.GROQ_API_KEY:
        raise LLMConfigError(
            "GROQ_API_KEY is not set. Create a key at https://console.groq.com/keys, "
            "then copy .env.example to .env and add it."
        )
    from langchain_groq import ChatGroq

    kwargs: dict = {
        "model": config.GROQ_MODEL,
        "api_key": config.GROQ_API_KEY,
        "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
        "max_tokens": config.LLM_MAX_TOKENS,
        "timeout": config.LLM_TIMEOUT_SECONDS,
        "max_retries": config.LLM_MAX_RETRIES,
    }
    if config.GROQ_MODEL.startswith("openai/gpt-oss") and config.GROQ_REASONING_EFFORT in {"low", "medium", "high"}:
        kwargs["reasoning_effort"] = config.GROQ_REASONING_EFFORT
    return ChatGroq(**kwargs)
