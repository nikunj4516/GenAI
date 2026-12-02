# Task 6 – OpenAI vs Ollama (short answers)

| | OpenAI (cloud, e.g. gpt-6-luna) | Ollama (local, e.g. llama3) |
|---|---|---|
| **Response quality** | Usually stronger: better reasoning, broader knowledge, longer and more polished answers, better at following instructions. | Good for everyday questions and summaries; small local models (7–8B) are more often vague or wrong on hard or rare topics. Quality depends on the model you pull. |
| **Latency** | Network round-trip plus provider load; typically fast and steady, no startup cost. | No network, but speed depends on your hardware: fast with a GPU, slow on a weak CPU; the first request loads the model into memory. |
| **Cost** | Pay per token (input + output). Cheap for small use, grows with traffic. | No per-request fee. You pay once for hardware / electricity; large models need a lot of RAM or a GPU. |
| **Privacy** | Prompts are sent to the provider's servers (check its data-retention terms). | Everything stays on your machine; works offline. Best for sensitive data. |

Latency in `task6_compare_openai_vs_ollama.py` is measured on your machine; the rest is general behaviour, so judge quality yourself from the printed answers.
