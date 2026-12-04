# Task 1: Understanding Tools (Conceptual)

## 1. What Is a Tool in an AI Agent?

A **tool** is a function that an AI agent can call to do something a language model cannot do by itself, for example search the web, run a calculation, query a database or read the clock.

Every tool has three parts:

| Part | Purpose | Example (`calculator`) |
|------|---------|------------------------|
| **Name** | How the agent refers to it | `calculator` |
| **Description** | Tells the LLM *when* to use it | "Evaluate a math expression. Use it for any arithmetic." |
| **Input schema** | Tells the LLM *what to send* | `expression: str` |

The LLM never runs a tool itself. It only decides which tool to call and with what input. The application runs the tool and gives the result back to the LLM.

## 2. Why Do Agents Need Tools?

- **Fresh knowledge:** An LLM only knows its training data. Tools such as web search or Wikipedia give it current and factual information.
- **Accuracy:** LLMs are unreliable at exact arithmetic and dates. A calculator and a clock tool give exact answers instead of guesses.
- **Private data:** Tools can query company databases and documents the model has never seen.
- **Actions:** Tools let an agent do things (send an email, create a ticket), not just talk about them.
- **Less hallucination:** The answer is based on what a tool returned, so it can be checked.

## 3. Difference Between a Chatbot and an Agent

| Chatbot | Agent |
|---------|-------|
| Replies from the model's knowledge (or from one fixed retrieval step) | Decides at run time which tools to use, and in what order |
| One input leads to one output | Loops: think, act, observe, repeat until the task is done |
| Cannot take actions or fetch live data | Can search, calculate, query data and take actions |
| Fixed flow written by the developer | The LLM chooses the flow |
| Easier to predict, cheaper and faster | More flexible, but slower, costlier and harder to control |

**Example:** asked "What is 18% of our Engineering headcount times 1500?", a chatbot guesses. An agent queries the employee database, then calls the calculator, then answers.
