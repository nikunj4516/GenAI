"""
Task 3 - Code assistant features.

Four functions (written in assistant.py) are demonstrated here:
  1. generate_code(request)           2. explain_code(code)
  3. fix_bug(code, error)             4. optimize_code(code)
Each returns a Result: the model's answer, the main code block, a list of problems found in the answer, the time taken.
The generated code is only parsed to check its syntax - it is never executed.

Run:  python PART1_CodeLlama_Ollama/task3_code_assistant_features.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import assistant
import models
import samples


def show(title, call_text, result):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
    print(f"Input: {call_text}\n")
    print(result.answer)
    print("\n" + "-" * 70)
    syntax = {None: "no code block", True: "code parses (valid syntax)", False: f"SYNTAX ERROR: {result.syntax_error}"}[result.syntax_ok]
    print(f"{result.seconds:.1f}s | attempts: {result.attempts} | {syntax} | answer problems: {'; '.join(result.problems) or 'none'}")


def main():
    try:
        llm = models.get_chat_model()          # checks Ollama + the model once, then the same model object is reused
    except models.ModelNotConfigured as error:
        models.fail(str(error))

    jobs = [
        ("1. Code generation", f'generate_code("{samples.PRIME_PROMPT}")', lambda: assistant.generate_code(samples.PRIME_PROMPT, llm=llm)),
        ("2. Code explanation", "explain_code(<pandas code on Movie_recommendation.csv>)", lambda: assistant.explain_code(samples.EXPLAIN_CODE, llm=llm)),
        ("3. Bug fixing (KeyError on the CSV column)", "fix_bug(<code with 'vote_avg'>, <traceback>)",
         lambda: assistant.fix_bug(samples.BUGGY_CODE, samples.BUGGY_ERROR, llm=llm)),
        ("3b. Bug fixing (ZeroDivisionError)", "fix_bug(<average of a list>, <traceback>)",
         lambda: assistant.fix_bug(samples.BUGGY_AVERAGE, samples.BUGGY_AVERAGE_ERROR, llm=llm)),
        ("4. Optimization suggestions (slow duplicate search)", "optimize_code(<nested loops over the titles>)",
         lambda: assistant.optimize_code(samples.SLOW_CODE, llm=llm)),
    ]
    for title, text, job in jobs:
        try:
            show(title, text, job())
        except Exception as error:      # noqa: BLE001
            print("\n" + title + "\n" + models.explain_error(error))
            break                         # the same problem would repeat for every job

    print("\nReading the output: a 7B model can be wrong. Run the fixed or improved code yourself and compare it with the original "
          "before you trust it.")


if __name__ == "__main__":
    main()
