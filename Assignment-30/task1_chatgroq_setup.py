"""Task 1: ChatGroq Setup.

  1. Create a Groq account and generate an API key -> https://console.groq.com/keys
  2. Configure the API key using environment variables (.env file, never in code)
  3. Initialize ChatGroq using LangChain

Run:  python "PART 1 — Groq Setup & Basic Chat/task1_chatgroq_setup.py"
"""
import sys
from importlib.metadata import version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 1: ChatGroq Setup")
    print("=" * 70)
    print(f"[1] langchain-groq version : {version('langchain-groq')}")
    print(f"    langchain-core version : {version('langchain-core')}")

    if not config.GROQ_API_KEY:
        print("[FAIL] GROQ_API_KEY not found.")
        print("       1) Create a key at https://console.groq.com/keys")
        print("       2) Copy .env.example to .env and set GROQ_API_KEY=<your key>")
        return 1
    key = config.GROQ_API_KEY
    print(f"[2] API key read from environment: {key[:4]}...{key[-4:]}  (never printed in full)")

    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"[3] ChatGroq initialised  : {type(llm).__name__}")
    print(f"    model                 : {llm.model_name}")
    print(f"    temperature           : {llm.temperature}")
    print(f"    max_tokens            : {llm.max_tokens}")
    print(f"    reasoning_effort      : {llm.reasoning_effort}")
    print(f"    timeout / retries     : {llm.request_timeout}s / {llm.max_retries}")

    print("\nConnection test ...")
    try:
        reply = llm.invoke("Reply with the single word: ready")
    except Exception as exc:  # network, bad key, retired model ...
        print(f"[FAIL] ChatGroq call failed ({type(exc).__name__}): {exc}")
        print("       Check the key, your internet connection, and that GROQ_MODEL still exists:")
        print("       https://console.groq.com/docs/models")
        return 1
    print(f"Model replied: {str(reply.content).strip()!r}")
    print("\n[OK] ChatGroq is configured and working.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
