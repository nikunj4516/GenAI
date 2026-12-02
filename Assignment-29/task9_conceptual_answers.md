# Task 9 – Conceptual Questions (short answers)

## 1. When to prefer OpenAI models
- You need the **best quality**: hard reasoning, coding, long or nuanced answers, many languages.
- You want to **start fast**: one API key, no hardware, nothing to install or maintain.
- Traffic is **small or unpredictable**: you pay only for what you use and the provider scales for you.
- You need extra features offered by the API (tool calling, structured output, vision, very long context).

## 2. When to prefer open-source models (Ollama)
- Data is **private or regulated** (health, finance, internal documents) and must not leave your machine or network.
- You must work **offline** or on a restricted network.
- Usage is **high and steady**, so per-token fees would add up and fixed hardware cost is cheaper.
- You want **control**: choose and pin the exact model version, tune it, no surprise deprecations or price changes.
- The task is simple enough (FAQs, summaries, classification) for a small model.

## 3. Trade-offs in production systems
- **Quality vs control:** cloud models are stronger; local models give control and privacy.
- **Latency:** the cloud adds network time but has fast hardware; local has no network but depends on your GPU/CPU.
- **Reliability:** an API can have outages, rate limits and deprecations; a local server is yours to keep running, patch and monitor.
- **Operations:** the cloud needs key management and spend limits; local needs hardware, model updates and capacity planning.
- A common design is a **router with fallback**: sensitive or simple requests go to the local model, hard ones to the cloud model, and either one covers for the other when it fails (this is what the model switch in Task 7 is a small version of).

## 4. Cost and scalability considerations
- **OpenAI:** cost = tokens in + tokens out, so it grows with traffic and with long prompts/histories (trimming the history keeps it down). Scaling up is easy; rate limits and the monthly bill are the limits.
- **Ollama:** no per-token fee, but you pay for GPUs/servers whether they are busy or idle. One machine serves only a few requests at once, so scaling means more machines, a load balancer and a serving stack, which is real engineering work.
- Rule of thumb: the cloud is cheaper at low or spiky volume; self-hosting can win at high, constant volume, if you can keep the hardware busy. Always estimate with your own token counts.
