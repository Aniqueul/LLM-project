# Report template (5–6 pages + appendix)

Page budget from the course document: Paper (1 p) · Reproduction (1 p) · New dataset (1 p) ·
Ablations and debugging (1½ p) · Error analysis (½ p) · Limitations, contributions and AI use (½ p).
Appendix (outside the 6 pages): bug diary and references.

Each section names the table or figure to use from `results/`. The **TBD** markers are numbers from your runs:
never write a number you did not get. The paper section is drafted from the PDF; rewrite it in your own words,
because the viva will test whether you understand it.

---

## Title
**How well does LLaVA see — and does it see in Urdu? Object hallucination, gestures and expressions under English and Urdu instructions**
Anique Ul Hassan Khan, Muhammad Talha Rauf — CS-417, NUST Balochistan Campus, Fall 2026

## 1. The paper (≈1 page)
**Problem.** Before LLaVA, vision models were built one task at a time (classification, detection, captioning) with
the task fixed in the model design, so a user could not just *ask* for what they wanted. Text LLMs had become general
assistants through instruction tuning on machine-generated data (Alpaca, Vicuna), but there was almost no
*image* instruction-following data to do the same for vision.

**Key idea 1: data generation without seeing the image.** Text-only GPT-4 gets two symbolic descriptions of a COCO
image, its captions and its object bounding boxes. From a few hand-written seed examples, it writes three kinds of
instruction data: multi-turn conversations, detailed descriptions and complex-reasoning questions.
This gives LLaVA-Instruct-158K: 58K conversations, 23K descriptions and 77K reasoning samples.

**Key idea 2: a simple connector.** A frozen CLIP ViT-L/14 encoder turns the image into grid features `Zv`.
A trainable linear projection `W` maps them into the word-embedding space of the Vicuna LLM: `Hv = W·Zv` (Eq. 1).
The LLM then reads the image as a sequence of "visual tokens" followed by the instruction. The loss is the normal
autoregressive loss, computed **only on the assistant's answer tokens** (Eq. 3, Table 2).

**Two-stage training.** (1) *Feature alignment*: CLIP and the LLM are frozen and only `W` is trained, on 595K filtered
CC3M image–caption pairs (1 epoch, lr 2e-3). The paper describes this as training "a compatible visual tokenizer for
the frozen LLM". (2) *End-to-end fine-tuning*: CLIP stays frozen, and `W` and the LLM are trained on the 158K
instruction data (3 epochs, lr 2e-5), or on ScienceQA. Training uses 8×A100 GPUs, about 4 h for stage 1 and
about 10 h for stage 2.

**Results.** On LLaVA-Bench (COCO), LLaVA scores 85.1% relative to a text-only GPT-4 that sees the ground-truth captions.
Without instruction tuning it scores 21.5%, and each data type adds to the score (Table 4). On LLaVA-Bench
(In-the-Wild) it scores 67.3%, compared with 38.1% for BLIP-2 and 19.1% for OpenFlamingo (Table 5). On ScienceQA it
reaches 90.92%. With GPT-4 as a *judge* that picks between LLaVA's and GPT-4's answers, it reaches 92.53%, a new
state of the art (Table 7). Ablations: features from CLIP's second-to-last layer are better than the last layer
(−0.96 when using the last); skipping pre-training costs 5.11; the 7B model loses 1.08 against the 13B model (Table 8).

**Limitations the authors report.** Hallucination (Appendix A). The model sometimes perceives the image as a
**"bag of patches"**: it answered *yes* to "Is there strawberry-flavored yogurt?" when the fridge only held yogurt and,
separately, strawberries. It struggles with high-resolution details and with knowledge-heavy and multilingual
content (the ICHIRAN ramen-shop sign). Its evaluation relies on GPT-4 as judge and does not measure *"the degree of
visual content hallucination"*. Our project measures exactly that, and extends it to Urdu.

**What we run.** The paper's own follow-up, LLaVA-1.5 [Liu et al. 2023b]: a 2-layer MLP projector, 336 px input
(24×24 = 576 visual tokens) and additional VQA data, as `llava-hf/llava-1.5-7b-hf` in 4-bit NF4 on a free T4.

## 2. Reproduction (≈1 page)
* Setup: 50 COCO val2014 photos from POPE (seed 417); all their POPE questions in 3 settings (≈900 yes/no);
  LLaVA-1.5's short-answer instruction; greedy decoding; bilingual answer parser plus POPE's original parser.
* **Table 1** ← `results/tables/01_pope_real_photos.md`: accuracy, precision, recall, F1, yes-ratio and
  false positives per setting. Compare with the LLaVA-1.5 paper (check the exact number in its Table 4) and
  explain any gap: 50 vs 500 images, 4-bit, parser.
* **Figure 1** ← `figures/01_pope_real_photos.png`, and the false-positive gallery `figures/01_pope_false_positives.png`.
* Open questions: descriptions and counts (manual check: `tables/01_real_photos_open_manual.md`, with Cohen's κ);
  TextVQA accuracy (`tables/01_textvqa.md`).
* One paragraph: which objects get hallucinated most (from `01_pope_false_positives.csv`), and whether this matches
  the paper's "bag of patches" observation (co-occurring objects → the adversarial setting).

## 3. New dataset (≈1 page)
* Why synthetic: exact labels, balanced classes (every gesture and expression in all 6 skin tones), no consent or
  licence issues, and objects that are present or absent *by construction*.
* Contents (Table 2 ← `02_dataset_questions.md`): 48 gestures (VRChat set + thumbs-down), 36 faces (6 expressions),
  16 avatar cards, 40 scenes (outdoor and indoor, counts 2–5, signs in English and Urdu); 2,374 questions, half in
  English and half in Urdu. Use one example figure per type (`figures/02_examples_*.png`).
* POPE-style negative sampling on the scenes (random / popular / adversarial), as in Li et al. (2023).
* Link to our FYP: the shared taxonomy and 60 labelled Urdu sentences (`fyp_bridge/`).
* Limitation: cartoons are cleaner than photos, so this set tests symbol interpretation, not real-world robustness.

## 4. Ablations and debugging (≈1½ pages)
* **English vs Urdu (main result of the additional work):** `03_accuracy_by_task_and_language.md` and its figure;
  interpretation accuracy `03_interpretation_accuracy.md`; unsupported claims `03_unsupported_claims_chair.md` and
  manual `03_manual_review_final.md` (with κ); language following `03_language_following.md`.
* A1 prompt format, A2 resolution, A3 Urdu on real photos, A4 answer-language instruction, (A5 4 vs 8 bit):
  `04_ablation_summary.md` plus the per-ablation tables. For each one: what you changed, what happened,
  and why you think it happened.
* Debugging: the 576-token check, determinism, batch-vs-single differences (`05` notebook), the unparsed-answer rate
  (`05_unparsed_rate.md`), speed and memory (`05_speed.md`). Refer to the bug diary in the appendix.
* Internals: attention heat maps (`05_attention_maps.png`) and the attention share per layer
  (`05_attention_share_per_layer.png`). Say what they show, and add the caveat that attention is not an explanation.

## 5. Error analysis (≈½ page)
Group the errors into types and count them: (a) yes-bias on absent co-occurring objects, (b) Urdu question not
understood → off-topic or English answer, (c) gesture confusions (`03_confusion_gesture_mcq_*.png`: which pairs?),
(d) invented objects in descriptions, (e) text reading of Urdu signs, (f) parser failures (from check 5).
Give 2–3 concrete examples with images from the failure galleries.

## 6. Limitations, contributions and AI use (≈½ page)
* Limitations: 50 images (small sample → confidence intervals), 4-bit, a synthetic domain, keyword-based automatic
  scoring of open answers (hence the manual check), Urdu translations by the authors, and a single model.
* Contributions / what we learned: one or two sentences per member (`docs/CONTRIBUTIONS.md`).
* AI use: from `docs/AI_USE.md`.

## Appendix A: bug diary
`docs/bug_diary.md`

## Appendix B: references
See README → References; add any tutorial or repository you used.
