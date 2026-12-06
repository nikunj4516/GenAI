"""
hf_models.py - creates the HuggingFace models and explains problems in plain words.

LOCAL models (downloaded once from the HuggingFace Hub, then run on your own computer - no token needed):
    get_seq2seq_llm()        -> HuggingFacePipeline   google/flan-t5-base          (a normal text-in / text-out LLM)
    get_pipeline_llm()       -> HuggingFacePipeline   Qwen/Qwen2.5-0.5B-Instruct    (plain LLM, no chat template)
    get_local_chat_model()   -> ChatHuggingFace       the SAME Qwen model, but messages go through its chat template

REMOTE model (HuggingFace Inference API, needs HF_TOKEN or HF_ENDPOINT_URL):
    get_remote_chat_model()  -> ChatHuggingFace(HuggingFaceEndpoint)   mistralai/Mistral-7B-Instruct-...

Other helpers: fail(), explain_error(), remote_ready(), remote_status(), openai_ready(), get_openai_chat_model().
"""

import contextlib
import os
import sys
import time
from functools import lru_cache

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # import first: loads .env, hides warnings


def fail(message):
    """Print a clear message and stop the current task (run_all.py continues with the next one)."""
    print("\n" + message)
    sys.exit(1)


def device_index():
    """0 = first GPU when one is available, -1 = CPU."""
    try:
        import torch
        return 0 if torch.cuda.is_available() else -1
    except ImportError:
        return -1


def device_name():
    return "GPU (cuda:0)" if device_index() == 0 else "CPU"


# ------------------------------------------------------------------ explaining errors
def explain_error(error, model_id=None):
    """Turn an exception into a short message that says what to check."""
    name, text = type(error).__name__, str(error)
    low = text.lower()
    if "401" in text or "invalid username or password" in low or "invalid token" in low or name.endswith("AuthenticationError"):
        hint = "The token was rejected. Check HF_TOKEN in .env (it needs permission to call Inference Providers) - or OPENAI_API_KEY for OpenAI."
    elif "gated" in low or "access to model" in low or "403" in text:
        hint = "This model is gated or not allowed for your token. Open its page on huggingface.co, accept the licence, or choose another model."
    elif "404" in text or "not found" in low or "not supported" in low or "model_not_supported" in low:
        hint = ("The model is not served by any Inference Provider (this changes over time). On the model page look for the "
                "'Inference Providers' box, or set HF_REMOTE_MODEL in .env to another model that has one.")
    elif "429" in text or "rate limit" in low or "quota" in low or "credit" in low:
        hint = "Rate limit or free quota used up. Wait a little, or check your Inference Providers usage on huggingface.co."
    elif "503" in text or "loading" in low or "timeout" in low or name.endswith(("Timeout", "TimeoutError", "APITimeoutError")):
        hint = "The model is busy or still loading on the server. Try again in a minute."
    elif name.endswith(("ConnectionError", "ConnectError", "APIConnectionError", "ProxyError", "LocalEntryNotFoundError")) or "connection" in low:
        hint = "Could not reach the server. Check your internet connection (and that huggingface.co is not blocked)."
    elif isinstance(error, (MemoryError,)) or "out of memory" in low:
        hint = "Not enough memory for this model. Use a smaller model (HF_SEQ2SEQ_MODEL / HF_CHAT_MODEL in .env)."
    else:
        hint = "See the error above."
    where = f" [{model_id}]" if model_id else ""
    return f"The model request failed{where} ({name}): {text[:300]}\n  -> {hint}"


@contextlib.contextmanager
def loading(model_id):
    """Wrap the download/loading of a local model so that a problem becomes a clear message."""
    print(f"Loading {model_id} on {device_name()} (the first run downloads it from the HuggingFace Hub and caches it)...")
    started = time.time()
    try:
        yield
    except (OSError, ValueError, ImportError) as error:
        fail(
            f"Could not load the model '{model_id}': {type(error).__name__}: {str(error)[:300]}\n"
            "  -> Check your internet connection and the model name (HF_SEQ2SEQ_MODEL / HF_CHAT_MODEL in .env).\n"
            "     To download it in advance:  huggingface-cli download " + model_id
        )
    print(f"  loaded in {time.time() - started:.1f}s")


def require_text2text_pipeline():
    """flan-t5 needs the 'text2text-generation' pipeline, which transformers 5.x removed -> stop with the fix."""
    import transformers
    from transformers.pipelines import SUPPORTED_TASKS

    if "text2text-generation" not in SUPPORTED_TASKS:
        fail(f"Your transformers version ({transformers.__version__}) no longer has the 'text2text-generation' pipeline that "
             "flan-t5 needs.\n  -> Install the version from requirements.txt:   pip install \"transformers<5\"\n"
             "     (best inside a fresh virtual environment:  python -m venv .venv  and  pip install -r requirements.txt)")


# ------------------------------------------------------------------ local models
@lru_cache(maxsize=None)
def get_seq2seq_llm(max_new_tokens=None):
    """google/flan-t5-base as a LangChain LLM (HuggingFacePipeline, task text2text-generation)."""
    from langchain_huggingface import HuggingFacePipeline

    require_text2text_pipeline()
    with loading(config.HF_SEQ2SEQ_MODEL):
        return HuggingFacePipeline.from_model_id(
            model_id=config.HF_SEQ2SEQ_MODEL,
            task="text2text-generation",
            device=device_index(),
            pipeline_kwargs={"max_new_tokens": max_new_tokens or config.HF_MAX_NEW_TOKENS, "do_sample": False},
        )


@lru_cache(maxsize=None)
def get_pipeline_llm(max_new_tokens=None):
    """The small chat model used as a PLAIN LLM (text in, text out; no chat template is applied)."""
    from langchain_huggingface import HuggingFacePipeline

    with loading(config.HF_CHAT_MODEL):
        return HuggingFacePipeline.from_model_id(
            model_id=config.HF_CHAT_MODEL,
            task="text-generation",
            device=device_index(),
            pipeline_kwargs={"max_new_tokens": max_new_tokens or config.HF_MAX_NEW_TOKENS,
                             "do_sample": False, "return_full_text": False},
        )


@lru_cache(maxsize=None)
def get_local_chat_model(max_new_tokens=None):
    """The same model as a CHAT model: ChatHuggingFace turns system/human messages into the model's chat format."""
    from langchain_huggingface import ChatHuggingFace

    llm = get_pipeline_llm(max_new_tokens)
    return ChatHuggingFace(llm=llm, tokenizer=llm.pipeline.tokenizer)


# ------------------------------------------------------------------ remote model (HuggingFace Inference API)
def remote_ready():
    """True when a token (or your own endpoint URL) is configured."""
    return bool(config.HF_TOKEN or config.HF_ENDPOINT_URL)


def remote_label():
    return f"{config.HF_REMOTE_MODEL} (HuggingFace Inference API)" if not config.HF_ENDPOINT_URL \
        else f"{config.HF_ENDPOINT_URL} (your Inference Endpoint)"


def remote_missing_message():
    return ("Remote model skipped: HF_TOKEN is not set.\n"
            "  -> Create a free token at https://huggingface.co/settings/tokens and put it after HF_TOKEN= in '.env'.\n"
            "     (Everything else in this assignment runs with the local models and needs no token.)")


@lru_cache(maxsize=None)
def get_remote_chat_model(max_new_tokens=None):
    """Mistral (or HF_REMOTE_MODEL) through the HuggingFace Inference API, wrapped for chat."""
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    if not remote_ready():
        fail(remote_missing_message())
    settings = {"task": "text-generation", "max_new_tokens": max_new_tokens or config.HF_MAX_NEW_TOKENS,
                "do_sample": False, "huggingfacehub_api_token": config.HF_TOKEN, "timeout": 120}
    if config.HF_ENDPOINT_URL:
        settings["endpoint_url"] = config.HF_ENDPOINT_URL
    else:
        settings["repo_id"] = config.HF_REMOTE_MODEL
    return ChatHuggingFace(llm=HuggingFaceEndpoint(**settings))


def remote_status():
    """Ask the Hub whether the remote model is served by an Inference Provider -> (state, detail).

    state is 'served', 'not served' or 'unknown' (no network, or the Hub did not say)."""
    if config.HF_ENDPOINT_URL:
        return "served", f"own endpoint {config.HF_ENDPOINT_URL}"
    try:
        from huggingface_hub import model_info

        info = model_info(config.HF_REMOTE_MODEL, expand=["inferenceProviderMapping"], token=config.HF_TOKEN)
        mapping = getattr(info, "inference_provider_mapping", None)
        if mapping is None:
            return "unknown", "the Hub did not report provider information"
        if isinstance(mapping, dict):
            providers = [f"{p} ({getattr(m, 'status', '?')})" for p, m in mapping.items()]
        else:
            providers = [f"{getattr(m, 'provider', '?')} ({getattr(m, 'status', '?')})" for m in mapping]
        if providers:
            return "served", "providers: " + ", ".join(providers)
        return "not served", "no Inference Provider currently serves this model"
    except Exception as error:      # offline, gated, unknown repo ...
        return "unknown", f"{type(error).__name__}: {str(error)[:120]}"


# ------------------------------------------------------------------ OpenAI (only Task 5)
def openai_ready():
    return bool(config.OPENAI_API_KEY)


def get_openai_chat_model():
    from langchain_openai import ChatOpenAI

    settings = {"model": config.OPENAI_CHAT_MODEL, "api_key": config.OPENAI_API_KEY, "timeout": 90, "max_retries": 2}
    if config.OPENAI_TEMPERATURE is not None:      # some newer models only accept their default temperature
        settings["temperature"] = float(config.OPENAI_TEMPERATURE)
    return ChatOpenAI(**settings)


# ------------------------------------------------------------------ running a model
def timed(function, *args, **kwargs):
    """(result, seconds). Errors are NOT caught here."""
    started = time.time()
    result = function(*args, **kwargs)
    return result, time.time() - started


def answer_text(result):
    """The text of an LLM result (a string) or of a chat result (a message)."""
    return result if isinstance(result, str) else str(getattr(result, "content", result))


# ------------------------------------------------------------------ Part 1: models WITHOUT LangChain
@lru_cache(maxsize=None)
def load_raw_seq2seq():
    """(tokenizer, model) of google/flan-t5-base loaded with plain `transformers`."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    with loading(config.HF_SEQ2SEQ_MODEL):
        tokenizer = AutoTokenizer.from_pretrained(config.HF_SEQ2SEQ_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(config.HF_SEQ2SEQ_MODEL)
    if device_index() == 0:
        model = model.to("cuda:0")
    model.eval()
    return tokenizer, model


def generate_raw(prompt, max_new_tokens=None):
    """Answer for one prompt from the plain transformers model: (text, seconds)."""
    import torch

    tokenizer, model = load_raw_seq2seq()
    started = time.time()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    inputs.pop("token_type_ids", None)          # some tokenizers add it; encoder-decoder models do not accept it
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens or config.HF_MAX_NEW_TOKENS, do_sample=False)
    return tokenizer.decode(ids[0], skip_special_tokens=True), time.time() - started


def remote_client():
    """huggingface_hub.InferenceClient for the remote model (no LangChain)."""
    from huggingface_hub import InferenceClient

    if not remote_ready():
        fail(remote_missing_message())
    if config.HF_ENDPOINT_URL:
        return InferenceClient(model=config.HF_ENDPOINT_URL, token=config.HF_TOKEN, timeout=120)
    return InferenceClient(model=config.HF_REMOTE_MODEL, token=config.HF_TOKEN, timeout=120)


def generate_remote(prompt, max_new_tokens=None):
    """Answer for one prompt from the remote model: (text, seconds). Raises the original error on failure."""
    client = remote_client()
    started = time.time()
    reply = client.chat_completion(messages=[{"role": "user", "content": prompt}],
                                   max_tokens=max_new_tokens or config.HF_MAX_NEW_TOKENS)
    return reply.choices[0].message.content or "", time.time() - started
