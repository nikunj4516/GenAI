# Task 7: ReAct Agent Overview (Conceptual)

## 1. What Is ReAct (Reason + Act)?

**ReAct** is a pattern in which a language model alternates between **reasoning** (writing down what it thinks) and **acting** (calling a tool), and then reads the result before deciding the next step.

The loop uses this text format:

```
Question:     the user's question
Thought:      what the agent thinks it should do next
Action:       the tool to call
Action Input: the input for the tool
Observation:  the tool's result (inserted by the program)
... repeat Thought / Action / Action Input / Observation ...
Thought:      I now know the final answer
Final Answer: the answer for the user
```

Short example:

```
Question: What is 18% of 2450 plus 125?
Thought: I need exact arithmetic, so I should use the calculator.
Action: calculator
Action Input: 2450 * 0.18 + 125
Observation: 566
Thought: I now know the final answer
Final Answer: 566
```

How it runs in this project (`app/agent.py`):

1. The prompt lists the tools and the format above.
2. The LLM writes a Thought, an Action and an Action Input, and stops (a stop sequence prevents it from inventing the Observation).
3. LangChain's `AgentExecutor` parses the text, runs the tool, and appends `Observation: ...` to the prompt.
4. The LLM is called again with everything so far. This repeats until it writes `Final Answer:` or the iteration limit is reached.

## 2. Why ReAct Agents Are Powerful

- **Reasoning guides actions:** Writing the thought first makes the model plan before it acts, which improves tool choices.
- **Actions ground the reasoning:** Real observations correct wrong assumptions, so there are fewer hallucinations.
- **Multi-step problems:** The agent can chain tools, for example database query, then calculator, then answer.
- **Self-correction:** If a tool returns an error (such as a wrong SQL column), the agent reads it and tries again.
- **Transparency:** The Thought / Action / Observation trace shows exactly why an answer was given, which helps debugging and trust.
- **Flexible:** New tools can be added without changing the agent logic, because the prompt lists whatever tools are available.

## Limits to Keep in Mind

- Every loop is another LLM call, so ReAct costs more time and tokens than a single call.
- The text format can break (a malformed Action). This project handles this with `handle_parsing_errors`, which asks the model to retry.
- An iteration limit is needed so the agent cannot loop forever.
