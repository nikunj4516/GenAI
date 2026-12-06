"""
Task 7 - Create a ChatPromptTemplate.

A ChatPromptTemplate is a template for a LIST OF MESSAGES (each with a role), not for one piece of text.
This task needs no model: it only builds the template and looks at what it produces.

Run:  python PART3_Chat_Prompt_Template/task7_create_chat_prompt_template.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import movies


def main():
    from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

    movie = movies.get_movies(["Inception"])[0]

    print("=" * 70 + "\n1) Create the template\n" + "=" * 70)
    chat_prompt = ChatPromptTemplate.from_messages([
        ("system", config.SYSTEM_MESSAGE),
        ("human", "{task}\n\nMovie: {title}\nDescription: {overview}"),
    ])
    print(f"\nType            : {type(chat_prompt).__name__}")
    print(f"Variables       : {sorted(chat_prompt.input_variables)}   (the {{placeholders}} you must fill in)")
    print(f"Message parts   : {[type(m).__name__ for m in chat_prompt.messages]}")

    print("\n" + "=" * 70 + "\n2) Fill it in  (data from " + os.path.basename(config.CSV_FILE) + ")\n" + "=" * 70)
    values = {"task": "Summarize the movie in one sentence.", "title": movie["title"], "overview": movie["overview"]}
    value = chat_prompt.invoke(values)
    print(f"\n.invoke() returns a {type(value).__name__}. As a list of messages (what a chat model receives):")
    for message in value.to_messages():
        print(f"  [{type(message).__name__:<13} role={message.type:<6}] {message.content[:150]}{'...' if len(message.content) > 150 else ''}")

    print("\nAs ONE piece of text (what a plain, non-chat LLM receives - the roles become 'System:' / 'Human:' labels):")
    print("  " + value.to_string().replace("\n", "\n  ")[:420] + "...")

    print("\n" + "=" * 70 + "\n3) Compared with a normal PromptTemplate\n" + "=" * 70)
    normal = PromptTemplate.from_template(config.SYSTEM_MESSAGE + "\n\n{task}\n\nMovie: {title}\nDescription: {overview}")
    normal_value = normal.invoke(values)
    print(f"\nPromptTemplate.invoke() returns a {type(normal_value).__name__}: ONE text, no roles.")
    print(f"  .to_messages() -> {[(m.type, len(m.content)) for m in normal_value.to_messages()]}   (the whole text becomes a single 'human' message)")
    print(f"ChatPromptTemplate keeps the roles apart: {[(m.type, len(m.content)) for m in value.to_messages()]}")


if __name__ == "__main__":
    main()
