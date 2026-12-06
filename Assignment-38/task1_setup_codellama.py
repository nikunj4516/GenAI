"""
Task 1 - Set up CodeLlama with Ollama.

  1. Install Ollama                      (the script checks that the server answers and tells you how to install it if not)
  2. Pull the model:  ollama pull codellama:7b      (the script can do it for you:  --pull)
  3. Verify that the model is running    (it is listed, loads into memory and answers a tiny prompt)

Run:  python PART1_CodeLlama_Ollama/task1_setup_codellama.py            (check only)
      python PART1_CodeLlama_Ollama/task1_setup_codellama.py --pull     (also downloads the model, about 3.8 GB, when it is missing)
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import models


def pull_model():
    """Download the model with the ollama Python package and print the progress."""
    import ollama

    print(f"\nPulling {config.OLLAMA_MODEL} (this can take several minutes the first time)...")
    last = ""
    for update in ollama.Client(host=config.OLLAMA_BASE_URL).pull(config.OLLAMA_MODEL, stream=True):
        status = getattr(update, "status", None) or (update.get("status") if isinstance(update, dict) else "") or ""
        total, done = getattr(update, "total", None), getattr(update, "completed", None)
        line = f"  {status}" + (f"  {done / total:.0%}" if total and done is not None else "")
        if line != last:
            print(line)
            last = line
    print("  pull finished.")


def main():
    print("=" * 70 + "\nStep 1 - Is Ollama installed and running?\n" + "=" * 70)
    ok, info = models.server_info()
    if not ok:
        models.fail(info)
    print(f"Ollama server : {config.OLLAMA_BASE_URL}  (version {info['version']})")
    print(f"Installed     : {', '.join(info['models']) or 'no models yet'}")

    print("\n" + "=" * 70 + f"\nStep 2 - Is {config.OLLAMA_MODEL} pulled?\n" + "=" * 70)
    if models.is_installed(config.OLLAMA_MODEL, info["models"]):
        print(f"Yes: {config.OLLAMA_MODEL} is installed.")
    elif "--pull" in sys.argv[1:]:
        try:
            pull_model()
        except Exception as error:      # noqa: BLE001
            models.fail(models.explain_error(error))
    else:
        models.fail(f"No: '{config.OLLAMA_MODEL}' has not been pulled yet.\n"
                    f"  -> Run:  ollama pull {config.OLLAMA_MODEL}\n"
                    f"     or run this script again with --pull")

    print("\n" + "=" * 70 + "\nStep 3 - Verify that the model is running\n" + "=" * 70)
    print("Sending a tiny prompt (the first call loads the model into memory, so it can take a while)...")
    try:
        llm = models.get_chat_model()
        started = time.time()
        reply = models.answer_text(llm.invoke("Reply with the single word: ready"))
        seconds = time.time() - started
    except Exception as error:      # noqa: BLE001
        models.fail(models.explain_error(error))
    print(f"Model answered in {seconds:.1f}s: {reply.strip()[:80]!r}")

    ok, info = models.server_info()
    running = info["running"] if ok else []
    print(f"Loaded in memory now (ollama ps): {', '.join(running) or 'nothing reported'}")
    if models.is_installed(config.OLLAMA_MODEL, running):
        print(f"\nVERIFIED: {config.OLLAMA_MODEL} is installed, loaded and answering.")
    else:
        print(f"\n{config.OLLAMA_MODEL} answered, but is not listed as loaded (Ollama may already have unloaded it). "
              "Check with:  ollama ps")


if __name__ == "__main__":
    main()
