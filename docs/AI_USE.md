# AI-use disclosure

The course policy asks us to disclose any AI tools used. Copy this section into the report (½ page budget) and
**edit it so it is accurate for what you actually did**.

**Tool:** Claude (Anthropic), used through the Claude app, on 6 December 2026.

**What the AI did**
* Read the course project document and the LLaVA paper, and proposed the project design: POPE reproduction,
  a synthetic EN/UR gesture–expression–scene set, ablations, and attention maps.
* Wrote the first version of the code (`g5llava/`, `app/`, `tools/`, `tests/`), the notebooks, the synthetic
  dataset generator and data, the Urdu question templates and sentences, and these documents.
* Checked the code with unit tests and a CPU "dry run" with a fake model. It did **not** run LLaVA:
  every number in `results/` comes from our own Colab runs.

**What we did** *(edit this list)*
* Proof-read and corrected the Urdu (native speakers) …
* Ran all notebooks on Colab, fixed the problems that came up (see `bug_diary.md`) …
* Did the manual check of the open answers independently, then agreed on the final labels …
* Interpreted the results, wrote the report and the slides, prepared for the viva …
* Changed / extended the code: …

**Responsibility.** We read the code and the paper, and we can explain every part of both.
We are responsible for the correctness of everything we submit.
