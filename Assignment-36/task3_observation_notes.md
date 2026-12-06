# Task 3 – Observing output quality (notes)

`task3_observe_output_quality.py` prints the real answers of your run. The points below are what is generally known about
these two models; **check each of them against your own output** and write down where it matched and where it did not.

**google/flan-t5-base (250M parameters, local)**
* Instruction-tuned, so it usually follows short instructions: simple facts, translation, classification, one-sentence summaries.
* Answers are typically very short (a few words), because it was trained on short targets.
* With only 250M parameters it knows fewer facts, writes weak creative text (poems) and can copy the input instead of summarizing it.
* Fast on a CPU, no token, no cost, and the data never leaves your computer.

**mistralai/Mistral-7B-Instruct (7B parameters, Inference API)**
* A chat/instruct model about 30x larger: usually fuller sentences, better general knowledge, better creative writing.
* Slower per request (network + shared servers), needs a token, free usage is limited, and the text is sent to HuggingFace.

**Which measurements are shown**
* *words / seconds* – size and speed of the answer.
* *flags* – `EMPTY`, `copies prompt`, `repeats itself`, `expected word missing`. They only catch simple, visible problems; an answer can
  have no flag and still be wrong or dull. The expected-word check exists only for prompts with one known answer (capital of Australia,
  Shakespeare, German greeting, the genres written in the CSV file).
