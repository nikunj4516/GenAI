# Task 1: Text-to-Math Agent Overview

## 1. What Is a Text-to-Math Problem?

A **Text-to-Math problem** is a math problem written in everyday language (a *word problem*) that must be turned into mathematical operations before it can be solved.

Example: *"Riya buys 3 notebooks at 45 rupees each and 2 pens at 12 rupees each. She pays with a 500 rupee note. How much change does she get?"*

Solving it takes two skills:

1. **Translate the text into math:** `3 * 45 + 2 * 12`, then `500 - total`.
2. **Calculate correctly:** `135 + 24 = 159`, `500 - 159 = 341`.

Typical kinds: arithmetic word problems, percentage problems (discounts, tax, growth) and simple algebra ("the sum of two consecutive integers is 85").

## 2. Why Are Agents Useful for Math Reasoning?

- **Exact calculations:** Language models predict text, so they can get arithmetic wrong, especially with decimals and percentages. An agent hands every calculation to a calculator tool, which is always exact.
- **Step by step:** An agent breaks a problem into small steps and checks each result before moving on.
- **Right tool for the job:** The agent chooses the calculator for arithmetic and an equation solver for algebra.
- **Self-correction:** If a tool returns an error (for example an invalid expression), the agent reads it and tries again.
- **Transparency:** The Thought / Action / Observation trace shows how the answer was reached, so a student or reviewer can verify it.
- **Context:** With session memory, a follow-up such as "now add 10% to that" can build on the earlier result.

## 3. Normal LLM Response vs Agent-Based Reasoning

| Normal LLM response | Agent-based reasoning |
|---------------------|-----------------------|
| One answer generated in a single pass | A loop: think, call a tool, observe, repeat, answer |
| Does the arithmetic "in its head", so it can make slips | Every calculation is done by a tool, so numbers are exact |
| Cannot check its own numbers | Reads tool results and can detect and fix errors |
| Reasoning is not guaranteed to be shown or correct | Each step and tool result is visible in the trace |
| Fast and cheap | Slower and costlier (several LLM calls), but more reliable for maths |

**Example:** "What is 18% GST on 2,040 rupees?" A plain LLM may answer 367.2 or 366.8 from memory. The agent calls `calculator("2040 * 0.18")`, observes `367.2`, and answers with that exact value.
