# Viva preparation (6–8 min each, paper + code)

Answers are short, so say them in your own words. Page numbers refer to the NeurIPS PDF.

## The paper
1. **What problem does LLaVA solve?** Building a general visual assistant that follows instructions. Vision models had
   fixed task interfaces, and there was no large image instruction-following dataset (p. 1–2).
2. **How was the training data made without paying annotators?** Text-only GPT-4 received COCO captions and bounding
   boxes (not the image) plus a few hand-written seed examples. It generated conversations, detailed descriptions and
   complex reasoning: 158K samples (p. 3–4).
3. **Why captions *and* boxes?** Captions describe the scene from several viewpoints. Boxes give object identity and
   location, so GPT-4 can reason about counts and spatial relations.
4. **Architecture?** CLIP ViT-L/14 vision encoder → trainable projection W → Vicuna LLM. `Hv = W·Zv` (Eq. 1).
5. **Why a simple linear layer and not a Q-Former or cross-attention?** It is lightweight, which allows fast
   data-centric experiments. The authors leave more complex connectors to future work (p. 4).
   LLaVA-1.5 later used a 2-layer MLP.
6. **What is trained in each stage?** Stage 1: only W (CLIP and the LLM frozen) on 595K CC3M pairs, which aligns
   image features with word embeddings. Stage 2: W + LLM (CLIP still frozen) on the 158K instruction data (p. 5).
7. **What is the loss?** The standard next-token (autoregressive) loss, computed only on the assistant's answer tokens
   (Eq. 3, Table 2).
8. **Why is the image placed before or after the question at random in the first turn?** As augmentation, so the model
   does not depend on one order (Eq. 2).
9. **How do they evaluate chat ability?** GPT-4 acts as a judge. It scores the candidate's answer and the answer of a
   text-only GPT-4 that sees the ground-truth description, on a scale of 1–10. They report the relative score
   (85.1% on LLaVA-Bench COCO).
10. **What does Table 4 show?** Instruction tuning matters (21.5% → 85.1%), and all three data types help, including
    reasoning data for conversation.
11. **ScienceQA result?** 90.92% alone. 92.53% when GPT-4 judges between LLaVA's and GPT-4's answers (new SOTA).
12. **Why use the second-to-last CLIP layer?** It keeps more localized detail. The last layer is more global and
    abstract (Table 8, −0.96).
13. **Limitations?** Hallucination; the "bag of patches" behaviour (yes to strawberry yogurt); high resolution;
    multilingual text; knowledge; and evaluation that relies on GPT-4.
14. **How is LLaVA-1.5 different?** An MLP projector, 336 px input (576 tokens), academic VQA data, and a
    short-answer prompt format.

## Our project
15. **Why 4-bit? What is NF4?** It lets a 7B model fit a free T4 (~4.5 GB instead of ~14 GB). NF4 is a 4-bit data type
    for normally distributed weights (QLoRA). Weights are dequantized to fp16 during matrix multiplication.
16. **What is POPE and why three settings?** Yes/no questions about present and absent objects. Absent objects are
    sampled randomly, from the most frequent objects, or adversarially from objects that co-occur with the ones in the
    image. Adversarial is hardest because the model "expects" those objects.
17. **What is a false positive here, and why does yes-ratio matter?** Answering *yes* about an absent object, i.e. a
    hallucination. A yes-ratio well above 0.5 shows a bias toward agreeing.
18. **How do you parse answers?** `g5llava/parsing.py`. The first explicit yes/no marker wins, with Urdu words matched
    on word boundaries; we also report POPE's original parser. Numbers come from digits, Urdu digits, or English and
    Urdu number words.
19. **What is CHAIR?** The share of mentioned objects that are not in the image (CHAIR_i), and the share of
    descriptions that contain any such object (CHAIR_s).
20. **Why a synthetic dataset?** Exact labels, balance across classes and skin tones, objects present or absent by
    construction, and no consent issues. Limitation: cartoons are not photos.
21. **Why manual checking if you have exact labels?** Open answers can be right in words our parser does not know, or
    partly right. Two independent annotators plus Cohen's kappa show how reliable our judgement is.
22. **What is Cohen's kappa?** Agreement corrected for chance: (p_o − p_e) / (1 − p_e). 1 = perfect, 0 = chance level.
23. **How does the attention heat map work?** We take the attention from the answer tokens to the 576 image-token
    positions, average it over heads and the middle layers, reshape it to 24×24, and overlay it on the 336×336 crop.
    It shows where information is read from; it is not proof of why the model answered.
24. **Why does batching change some answers?** Left padding shifts positions, and 4-bit fp16 arithmetic is not exactly
    order-independent. We measured how often it happens (notebook 05, check 3).
25. **What would you do with more time or compute?** All 500 POPE images; fp16 vs 4-bit; LLaVA-1.6 or a multilingual
    VLM; real gesture photos; fine-tuning on a small Urdu visual-instruction set (stage 2 with LoRA).

## Code walk-through: be able to point to
* where the prompt is built (`model.build_prompt`) and where generation happens (`model.ask_batch`)
* how resuming after a disconnect works (`runner.run` + JSONL cache)
* how POPE negatives are sampled for the synthetic scenes (`synth/generate.py`, after "POPE-style negative sampling")
* how a hand gesture is drawn (`synth/draw.py`, `GESTURE_SPEC` + `draw_hand_layer`)
* where the 576 image tokens are found (`attention.attention_map`)
