# Task 1: Understanding Chat Messages

## 1. What are SystemMessage, HumanMessage and AIMessage?

They are the three kinds of messages of a chat model. Each one has a *role* and a *content*.

| Message | Role | Who writes it | Purpose |
|---|---|---|---|
| `SystemMessage` | system | the developer | Sets the behaviour, tone, rules and background facts of the assistant ("You are a support agent for CineStream..."). Normally the first message. |
| `HumanMessage` | user | the user | A question or statement of the user. |
| `AIMessage` | assistant | the model | A reply of the model. Adding earlier `AIMessage`s to the next request is how the model "remembers" what it said. |

A conversation is a list of these messages, for example `[SystemMessage, HumanMessage, AIMessage, HumanMessage]`.
The model is stateless: it only knows what is in the list that is sent with the current request.

## 2. Why is message-based prompting better than single prompts?

- **Context:** earlier questions and answers travel with the new question, so follow-ups such as "Give an example"
  or "What about tuples?" can be understood. A single string has no memory.
- **Separation of roles:** the rules (system) are kept apart from the user's text, so a user message is less likely to
  override the instructions, and the instructions can be changed without touching the user's input.
- **Matches how chat models are trained:** the models are trained on role-tagged conversations and follow them better
  than one long block of text.
- **Easy to manage:** a list can be trimmed, summarized, stored or replayed message by message (Tasks 3 and 4),
  and few-shot examples can be given as real question/answer pairs.
- **Structured tools:** features such as tool calls and structured output are attached to messages.

A single prompt is fine for a one-off task ("Translate this sentence"); a chatbot needs messages.
