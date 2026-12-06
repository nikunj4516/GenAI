"""
Task 8 - Use system + human messages.

  system message = WHO the assistant is and HOW it must answer (stays the same for every question)
  human message  = the user's actual request (changes every time)

Four ways to write the same thing are shown and compared. No model is needed.

Run:  python PART3_Chat_Prompt_Template/task8_system_and_human_messages.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import movies


def show(title, prompt, values):
    print(f"\n{title}")
    for message in prompt.invoke(values).to_messages():
        print(f"  {message.type:<7}: {message.content[:130].replace(chr(10), ' ')}{'...' if len(message.content) > 130 else ''}")


def main():
    from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate

    movie = movies.get_movies(["The Matrix"])[0]
    values = {"task": "Name the main genre of the movie in one or two words.", "title": movie["title"], "overview": movie["overview"]}
    human = "{task}\n\nMovie: {title}\nDescription: {overview}"

    print("=" * 70 + "\nA) Tuples (role, text) - the short way\n" + "=" * 70)
    a = ChatPromptTemplate.from_messages([("system", config.SYSTEM_MESSAGE), ("human", human)])
    show("Messages:", a, values)

    print("\n" + "=" * 70 + "\nB) Message template classes - the explicit way\n" + "=" * 70)
    b = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(config.SYSTEM_MESSAGE),
        HumanMessagePromptTemplate.from_template(human),
    ])
    show("Messages:", b, values)
    print(f"\nA and B give identical messages: {a.invoke(values).to_messages() == b.invoke(values).to_messages()}")

    print("\n" + "=" * 70 + "\nC) Placeholders in the SYSTEM message too (a configurable assistant)\n" + "=" * 70)
    c = ChatPromptTemplate.from_messages([
        ("system", "You are a {role}. Answer in at most {sentences} sentences. Use only the movie information you are given."),
        ("human", human),
    ])
    print(f"\nVariables: {sorted(c.input_variables)}")
    show("As a movie critic, 1 sentence:", c, {**values, "role": "strict movie critic", "sentences": 1})
    show("As a teacher for children, 2 sentences:", c, {**values, "role": "teacher who explains things to 10-year-olds", "sentences": 2})

    print("\n" + "=" * 70 + "\nD) Fix some values in advance with .partial()\n" + "=" * 70)
    d = c.partial(role="movie expert", sentences=3)
    print(f"\nVariables left to fill in: {sorted(d.input_variables)}")
    show("Messages:", d, values)

    print("\n" + "=" * 70 + "\nE) What happens when a value is missing\n" + "=" * 70)
    try:
        a.invoke({"task": "Summarize the movie."})
    except Exception as error:      # noqa: BLE001 - shown on purpose
        print(f"\n{type(error).__name__}: {str(error).splitlines()[0][:160]}")
        print("  -> a clear error BEFORE the model is called, so no time or money is wasted on a broken prompt.")


if __name__ == "__main__":
    main()
