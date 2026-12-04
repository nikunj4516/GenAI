"""Task 10: AI Agent Assistant (final mini project).

An agent that
  * answers questions            (company policies, product / IT documents, Wikipedia, web search)
  * performs calculations        (calculator)
  * retrieves information        (employee database, document search, date and time)
  * chooses the tools by itself  (ReAct: Think -> Act -> Observe -> Answer)

It also remembers the last few turns, so follow-ups like "and for Sales?" work.

Run (interactive):  python "PART 5 — Mini Project AI Agent Assistant/task10_agent_assistant.py"
One question     :  ... --query "How many people work in Sales?"
Demo questions   :  ... --demo
Hide the trace   :  ... --no-trace
Commands inside the chat: /tools  /trace on|off  /reset  /help  /exit
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.agent import AgentAssistant, AgentError, AgentRun, default_tools, format_trace  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402

HELP = "Commands: /tools  /trace on|off  /reset  /help  /exit"

DEMO_QUESTIONS = [
    "What is 18% of 2450, plus 125?",
    "What is the company's remote work policy?",
    "How many people work in Engineering, and what is the total cost of a 1500 dollar bonus for each of them?",
    "How do I reset my password and connect to the VPN?",
    "What is the current date and time in Tokyo?",
    "Who created the Python programming language?",
]


def answer_question(agent: AgentAssistant, question: str, show_trace: bool) -> bool:
    try:
        run: AgentRun = agent.ask(question)
    except ValueError as exc:
        print(f"[Input] {exc}")
        return False
    except AgentError as exc:
        print(f"[Error] {exc}")
        return False
    if show_trace:
        print("\n--- Reasoning trace ---")
        print(format_trace(run))
        print("-----------------------")
    else:
        print(f"\nAgent: {run.answer}")
    tools = ", ".join(run.tools_used) or "none"
    print(f"(tools used: {tools} | {len(run.steps)} step(s) | {run.elapsed_seconds:.1f}s)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="ReAct AI agent assistant")
    parser.add_argument("--query", help="ask one question and exit")
    parser.add_argument("--demo", action="store_true", help="run the demo questions and exit")
    parser.add_argument("--no-trace", action="store_true", help="show only the final answer")
    args = parser.parse_args()

    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1
    tools = default_tools()
    agent = AgentAssistant(llm, tools)
    show_trace = not args.no_trace

    print("=" * 70)
    print("AI Agent Assistant (ReAct, LangChain + Groq)")
    print("=" * 70)
    print(f"Model: {config.GROQ_MODEL} | tools: {', '.join(t.name for t in tools)}")

    if args.query:
        return 0 if answer_question(agent, args.query, show_trace) else 1
    if args.demo:
        ok = True
        for number, question in enumerate(DEMO_QUESTIONS, start=1):
            print(f"\n{'=' * 70}\nDemo {number}: {question}")
            ok = answer_question(agent, question, show_trace) and ok
        return 0 if ok else 1

    print(HELP)
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if not text:
            continue
        command = text.lower()
        if command in {"/exit", "/quit", "exit", "quit"}:
            print("Bye!")
            return 0
        if command == "/help":
            print(HELP)
        elif command == "/tools":
            for tool in tools:
                print(f"  - {tool.name}: {' '.join(tool.description.split())[:110]}...")
        elif command in {"/trace on", "/trace off"}:
            show_trace = command.endswith("on")
            print(f"Reasoning trace {'on' if show_trace else 'off'}.")
        elif command == "/reset":
            agent.reset()
            print("Conversation memory cleared.")
        elif command.startswith("/"):
            print(f"Unknown command. {HELP}")
        else:
            answer_question(agent, text, show_trace)


if __name__ == "__main__":
    sys.exit(main())
