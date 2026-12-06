"""
Task 5 - Replace OpenAI with HuggingFace in an LLM chain.

The chain is  prompt | model | output parser.  Moving from OpenAI to HuggingFace changes ONE thing: the model object.
The prompt, the parser and the way the chain is called stay exactly the same.

  1) the chain with OpenAI          (runs only when OPENAI_API_KEY is set - you do not need it for this assignment)
  2) the same chain with HuggingFace (google/flan-t5-base, local)
  3) the classic LLMChain class with the HuggingFace model

Run:  python PART2_LangChain_Integration/task5_replace_openai_with_huggingface.py
"""

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chains
import config
import hf_models
import movies


def main():
    movie = movies.get_movies(["Toy Story"])[0]
    question = f"In one sentence, what is the movie '{movie['title']}' about? {movie['overview']}"
    print(f"Question (from {os.path.basename(config.CSV_FILE)}): {question}\n")

    print("The chain, written once for every model:\n")
    print("    def question_chain(llm):\n"
          "        prompt = PromptTemplate.from_template(\"Answer the question briefly.\\n\\n{question}\")\n"
          "        return prompt | llm | StrOutputParser()\n")

    print("=" * 70 + "\n1) OpenAI\n" + "=" * 70)
    openai_chain = None
    if hf_models.openai_ready():
        try:
            openai_chain = chains.question_chain(hf_models.get_openai_chat_model())
            answer, seconds = hf_models.timed(openai_chain.invoke, {"question": question})
            print(f"model  : {config.OPENAI_CHAT_MODEL}\nanswer : {answer.strip()}   ({seconds:.1f}s)")
        except Exception as error:      # noqa: BLE001
            print(hf_models.explain_error(error, config.OPENAI_CHAT_MODEL))
    else:
        print("OPENAI_API_KEY is not set - skipped. (That is fine: the point of this task is that you do not need it.)")

    print("\n" + "=" * 70 + "\n2) The same chain with HuggingFace  (llm = HuggingFacePipeline)\n" + "=" * 70)
    hf_llm = hf_models.get_seq2seq_llm()
    hf_chain = chains.question_chain(hf_llm)
    answer, seconds = hf_models.timed(hf_chain.invoke, {"question": question})
    print(f"model  : {config.HF_SEQ2SEQ_MODEL}\nanswer : {answer.strip()}   ({seconds:.1f}s)")

    print("\nWhat changed between the two chains?")
    for label, chain in (("OpenAI     ", openai_chain), ("HuggingFace", hf_chain)):
        if chain is not None:
            print(f"  {label}: " + " | ".join(type(step).__name__ for step in chain.steps))
    if openai_chain is None:
        print("  OpenAI     : (not built without a key) it would read: PromptTemplate | ChatOpenAI | StrOutputParser")
    print("  -> only the middle step is different.")

    print("\n" + "=" * 70 + "\n3) The classic LLMChain class with the HuggingFace model\n" + "=" * 70)
    try:
        from langchain_classic.chains import LLMChain
        from langchain_core.prompts import PromptTemplate

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            classic = LLMChain(llm=hf_llm, prompt=PromptTemplate.from_template(chains.QUESTION_TEMPLATE))
            result, seconds = hf_models.timed(classic.invoke, {"question": question})
        print(f"LLMChain returns a dict: keys = {list(result)}\nanswer : {result['text'].strip()}   ({seconds:.1f}s)")
    except ImportError:
        print("langchain-classic is not installed (pip install langchain-classic) - the `prompt | llm | parser` chain above is the "
              "recommended way in LangChain 1.x anyway.")


if __name__ == "__main__":
    main()
