"""Task 8: Build a ReAct Agent.

  1. Create a ReAct-style prompt            (app/agent.py -> REACT_TEMPLATE)
  2. Attach tools to the agent              (create_react_agent + AgentExecutor)
  3. The agent can: Think -> Act (call a tool) -> Observe -> Answer

Run:  python "PART 4 — Creating a ReAct AI Agent/task8_build_react_agent.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.agent import AgentAssistant, AgentError, build_react_prompt, default_tools, format_trace  # noqa: E402
from app.llm import LLMConfigError, get_llm  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TASK 8: Build a ReAct Agent")
    print("=" * 70)

    prompt = build_react_prompt()
    print("\n--- 1. The ReAct prompt template ---")
    print(f"Input variables: {sorted(prompt.input_variables)}")
    print(prompt.template)

    try:
        llm = get_llm()
    except LLMConfigError as exc:
        print(f"[FAIL] {exc}")
        return 1

    tools = default_tools()
    print("\n--- 2. Tools attached to the agent ---")
    for tool in tools:
        print(f"  - {tool.name}")
    agent = AgentAssistant(llm, tools)
    print(f"\nAgent ready: model={config.GROQ_MODEL}, max_iterations={agent.max_iterations}")

    question = "What is 18% of 2450, plus 125?"
    print("\n--- 3. Think -> Act -> Observe -> Answer ---")
    try:
        run = agent.ask(question)
    except AgentError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(format_trace(run))
    print(f"\n({len(run.steps)} tool call(s), {run.elapsed_seconds:.2f}s)")

    checks = {
        "THINK: the agent wrote a thought before acting": bool(run.steps and run.steps[0].thought),
        "ACT: the agent called a tool": bool(run.steps),
        "OBSERVE: the tool result was read": bool(run.steps and run.steps[0].observation),
        "ANSWER: the final answer is correct (566)": "566" in run.answer.replace(",", ""),
    }
    print("\n" + "=" * 70)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
