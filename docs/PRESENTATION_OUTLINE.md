# Presentation (10 min) + live demo (5 min)

Split the slides so each member presents half. The order of presenters is random, so **both must know every slide**.

| # | slide | content | time |
|---|---|---|---|
| 1 | Title | paper, group, one-line question: *"Does LLaVA see what is there, and does it understand Urdu instructions?"* | 0:20 |
| 2 | Problem before LLaVA | one model per vision task; LLMs follow instructions but have no image-instruction data | 0:50 |
| 3 | Key idea 1: GPT-4 writes the data | captions + boxes → conversation / description / reasoning (158K); show the paper's Table 1 example | 1:00 |
| 4 | Key idea 2: architecture | CLIP ViT-L/14 → projection W → Vicuna; Eq. 1; image = 576 tokens (LLaVA-1.5) | 1:00 |
| 5 | Two-stage training | stage 1: only W (595K CC3M); stage 2: W + LLM (158K); loss only on answers | 0:45 |
| 6 | Paper results + limitations | 85.1% relative score; ScienceQA 92.53% with GPT-4 judge; "bag of patches" yogurt example | 0:50 |
| 7 | Our setup | LLaVA-1.5-7B 4-bit on a free T4; POPE on 50 photos; the synthetic EN/UR set; greedy decoding | 0:45 |
| 8 | Reproduction results | POPE table + bar chart; false positives in the adversarial setting; 1 failure image | 1:00 |
| 9 | New dataset | 4 example images (gesture, face, avatar, scene with Urdu sign); exact labels; FYP link | 0:45 |
| 10 | English vs Urdu | accuracy bars, unsupported claims, language following, manual-check κ | 1:00 |
| 11 | Ablations | one-line finding each for A1–A4 | 0:45 |
| 12 | Inside the model | attention heat maps: a correct answer vs a hallucination | 0:30 |
| 13 | Limitations + what we learned | 3 bullets each | 0:30 |

## Demo script (5 min, `06_Gradio_Demo`)
1. `gesture_thumbs_up_0`, English multiple choice → answer + heat map on the thumb. Switch to Urdu → compare. (1 min)
2. `scene_indoor_03`, "Is there a chair?" (no chair is drawn; the table makes it an adversarial negative) → hallucination?
   Look at where it attends. (1 min)
3. `scene_outdoor_04` (Urdu sign "بس اسٹاپ") → "What is written on the sign?", in English and Urdu.
   This is the paper's multilingual-text limitation. (1 min)
4. A photo of your own hand making a gesture (take it on the spot) → multiple-choice question. (1 min)
5. Questions. (1 min)

Backup: screenshots / a screen recording of each step, in case Colab or the Wi-Fi fails.
