"""Generate all Colab notebooks (and the combined one) from one place.

    python tools/build_notebooks.py

Edit the cell text here, then re-run, so the separate notebooks and the combined
notebook never drift apart.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbtools import code, combine, md, notebook, write  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks")

# ---------------------------------------------------------------------------- shared cells
SETUP = code(r'''
#@title Setup - run once per session (installs, mounts Drive, gets the code)
REPO_URL = "https://github.com/YOUR-GITHUB-USERNAME/llava-g5-cs417.git"   # <-- your repo URL

import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run("pip -q install -U 'transformers>=4.48,<5' accelerate bitsandbytes datasets "
                   "gradio tabulate arabic-reshaper python-bidi", shell=True, check=True)
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE = "/content/drive/MyDrive/G5_LLaVA"
    os.makedirs(DRIVE, exist_ok=True)
    REPO = "/content/llava-g5-cs417"
    if not os.path.isdir(REPO):
        zip_path = f"{DRIVE}/llava-g5-cs417.zip"
        if "YOUR-GITHUB-USERNAME" not in REPO_URL:
            subprocess.run(["git", "clone", "-q", REPO_URL, REPO], check=True)
        elif os.path.exists(zip_path):
            subprocess.run(["unzip", "-q", "-o", zip_path, "-d", "/content"], check=True)
        else:
            raise SystemExit("Set REPO_URL above to your GitHub repo, or upload llava-g5-cs417.zip "
                             "to MyDrive/G5_LLaVA/ in Google Drive.")
    else:
        subprocess.run(["git", "-C", REPO, "pull", "-q"], check=False)
    RESULTS = f"{DRIVE}/results"          # on Drive, so a disconnect loses nothing
else:
    REPO = os.path.abspath(".." if os.path.basename(os.getcwd()) == "notebooks" else ".")
    RESULTS = os.path.join(REPO, "results")
os.chdir(REPO)
sys.path.insert(0, REPO)

from g5llava.paths import Paths
paths = Paths(REPO, RESULTS)
import torch, transformers
print("transformers", transformers.__version__, "| torch", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "NONE -> Runtime > Change runtime type > T4 GPU, then run this cell again")
print("Results folder:", RESULTS)
''', tags=["setup"])

SYNC = code(r'''
#@title Copy tables, figures and review sheets into the repo (so you can commit them)
paths.sync_to_repo()
''', tags=["standalone-only"])

LOAD_SDPA = code(r'''
#@title Load LLaVA-1.5-7B in 4-bit (~3 min the first time, ~4.5 GB of GPU memory)
from g5llava.model import load_llava, ask, build_prompt, gpu_mem_gb
model = processor = None
model, processor = load_llava(quant="4bit", attn="sdpa")
''')

LOAD_EAGER = code(r'''
#@title Load LLaVA-1.5-7B in 4-bit with *eager* attention (needed to read attention weights)
import gc
from g5llava.model import load_llava, ask, build_prompt, gpu_mem_gb
model = processor = None; gc.collect()
model, processor = load_llava(quant="4bit", attn="eager")
''')

IMPORTS = code(r'''
import json, os, random
import numpy as np, pandas as pd
from PIL import Image
from IPython.display import display, Markdown
import matplotlib.pyplot as plt
from g5llava import experiments as E, runner, viz, prompts as P
from g5llava.pope import load_pope_subset, load_textvqa_subset
pd.set_option("display.max_colwidth", 120)
ann, QS = E.load_synthetic(REPO)
print(len(ann), "synthetic images,", len(QS), "synthetic questions")
''')

# ---------------------------------------------------------------------------- 01 reproduction
NB01 = [
    md(r'''
# 01 - Reproduction: LLaVA-1.5-7B (4-bit) on POPE + open questions
**CS-417 Large Language Models, Group G5** - Anique Ul Hassan Khan, Muhammad Talha Rauf
Paper: *Visual Instruction Tuning* (Liu, Li, Wu, Lee - NeurIPS 2023)

**Core task (P20):** run LLaVA-1.5-7B in 4-bit on 50 photos; ask yes/no questions about present and absent
objects (POPE), plus open questions about description, counting and text reading.
**Evidence:** accuracy, false-positive answers to absent-object questions, representative failures.

Runtime: **T4 GPU** (Runtime > Change runtime type). Total time about 35-45 min. Every answer is saved to Drive,
so if Colab disconnects, run all cells again and it continues where it stopped.
'''),
    SETUP,
    md(r'''
## 1. The paper in brief (what we are reproducing)
* **Problem before LLaVA.** Vision models had a fixed interface (one model per task: classify, caption, detect).
  Instruction tuning made *text* LLMs follow any instruction, but there was almost no *image*-instruction data.
* **Key idea 1 - data.** Use text-only GPT-4 as a teacher. Give it COCO captions and bounding boxes (not the image)
  and ask it to write conversations, detailed descriptions and complex-reasoning Q&A: **158K** samples
  (58K conversation, 23K description, 77K reasoning).
* **Key idea 2 - model.** CLIP ViT-L/14 image features `Zv` -> a trainable projection `W` -> visual tokens
  `Hv = W·Zv` in the word-embedding space of the Vicuna LLM (Eq. 1). The LLM reads the image as a sequence of tokens.
* **Training.** Stage 1: freeze CLIP and the LLM, train only `W` on 595K CC3M image-caption pairs (feature alignment).
  Stage 2: keep CLIP frozen, fine-tune `W` and the LLM on the 158K instruction data. Loss only on the answer tokens (Eq. 3).
* **Results.** 85.1% relative score vs. text-only GPT-4 on LLaVA-Bench (COCO); 67.3% on LLaVA-Bench (In-the-Wild);
  ScienceQA 90.92%, and 92.53% (new SOTA) when GPT-4 acts as a judge between LLaVA and GPT-4.
* **Limitations the authors report.** Hallucination; the model sometimes treats the image as a *"bag of patches"*
  (it said **yes** to "strawberry-flavored yogurt?" when the fridge had yogurt and strawberries separately);
  weak on high-resolution details, multilingual text (the ICHIRAN ramen sign) and knowledge-heavy questions.

**What we run:** `llava-hf/llava-1.5-7b-hf`, the follow-up *LLaVA-1.5* (Liu et al., 2023b, "Improved Baselines with
Visual Instruction Tuning", cited as [31] in the paper): same idea, but a 2-layer MLP projector, 336 px images
(24×24 = 576 visual tokens) and extra academic VQA data. We load it in **4-bit** (bitsandbytes NF4) so it fits a free T4.

**Why POPE:** the paper's appendix lists *"the degree of visual content hallucination"* as an aspect its own benchmark
does not measure. POPE (Li et al., 2023) measures exactly that with yes/no questions about objects that are or are not in the photo.
'''),
    code(r'''
#@title Settings
N_POPE_IMAGES = 50     # course requirement: 50 photos
BATCH_SIZE    = 8      # lower to 4 if you get "CUDA out of memory"
RUN_DESCRIBE  = True   # open question: detailed description of each photo
RUN_COUNT     = True   # open question: counting
RUN_TEXTVQA   = True   # open question: text reading on 50 TextVQA photos
'''),
    IMPORTS,
    LOAD_SDPA,
    md("## 2. Smoke test - one image, one question\nCheck the prompt format and that the model answers sensibly before running hundreds of questions."),
    code(r'''
img = Image.open(ann["gesture_thumbs_up_0"]["path"])
q = P.gesture_mcq("en")
print("Prompt:", repr(build_prompt(processor, q)))
display(img.resize((224, 224)))
print("Answer:", ask(model, processor, img, q, max_new_tokens=16))
print(f"GPU memory in use: {gpu_mem_gb():.2f} GB")
'''),
    md(r'''
## 3. POPE on 50 real photos (COCO val2014)
Downloads `lmms-lab/POPE` from the Hugging Face hub (about 1-2 GB, once), picks 50 images with a fixed seed and
keeps every question about them in all three settings (**random / popular / adversarial** negatives, 6 questions
per image per setting -> about 900 yes/no questions). The question format is POPE's: *"Is there a {object} in the image?"*,
with LLaVA-1.5's short-answer instruction appended.
'''),
    code(r'''
rows = load_pope_subset(paths.pope_data, n_images=N_POPE_IMAGES)
pr = pd.DataFrame(rows)
display(pr.groupby(["setting", "gold"]).size().unstack())
pr.head(3)
'''),
    code(r'''
#@title Run POPE (about 10 min on a T4; resumable)
items = E.pope_items(rows, lang="en", suffix=True)
raw = runner.run(items, model, processor, f"{paths.cache}/pope_real.jsonl", batch_size=BATCH_SIZE, desc="POPE")
pope = E.score_pope(raw)
t_pope = E.pope_summary(pope)
overall = E.pope_summary(pope.assign(setting="all"))
t_pope = pd.concat([t_pope, overall], ignore_index=True)
paths.table(t_pope, "01_pope_real_photos")
display(t_pope.round(3))
print("False-positive answers (said 'yes' to an ABSENT object):",
      int(t_pope.query("setting != 'all'")["false_positives"].sum()), "of",
      int((pope["gold"] == "no").sum()), "absent-object questions")
'''),
    code(r'''
viz.pope_bars(t_pope[t_pope.setting != "all"], path=paths.fig("01_pope_real_photos"),
              title="POPE on 50 COCO photos - LLaVA-1.5-7B 4-bit")
plt.show()
'''),
    md(r'''
**Comparing with published numbers.** The LLaVA-1.5 paper reports POPE for LLaVA-1.5-7B in 16-bit on all 500 POPE
images (F1 around 86, averaged over the three settings - check Table 4 of Liu et al., 2023b, before you quote it).
Differences in our run come from: (1) 50 images instead of 500, so roughly ±3 points of sampling noise;
(2) 4-bit quantisation; (3) the answer parser - `f1_official_parser` uses POPE's original rule
('no' if the first sentence contains *no/not*, else 'yes') for a like-for-like comparison.
Expect accuracy to fall from *random* to *popular* to *adversarial*, with false positives concentrated in the adversarial setting.
'''),
    code(r'''
#@title Representative failures: 'yes' to objects that are NOT in the photo
fp = pope[(pope.gold == "no") & (pope.pred == "yes")]
print(fp.groupby("setting").size().rename("false positives"))
print("Most hallucinated objects:", fp["probe"].value_counts().head(10).to_dict())
show = fp.groupby("setting").head(3)
viz.image_grid([Image.open(p) for p in show["image"]],
               [f"[{s}] {q.splitlines()[0]}\n-> {a}" for s, q, a in zip(show.setting, show.question, show.answer)],
               cols=3, path=paths.fig("01_pope_false_positives"), title="False positives (absent object, model said yes)")
plt.show()
fp[["setting", "image_id", "question", "answer"]].to_csv(f"{paths.tables}/01_pope_false_positives.csv", index=False)
'''),
    md(r'''
## 4. Open questions on the same 50 photos: description and counting
Real photos have no exact ground truth for free-form answers, so these answers go into a **review sheet** that both
members check by hand (exact counting and text-reading ground truth is in the synthetic set, notebook 03).
For counting we ask about an object that POPE says *is* in the photo.
'''),
    code(r'''
img_ids = sorted(pr.image_id.unique())
path_of = dict(zip(pr.image_id, pr.image))
open_items = []
if RUN_DESCRIBE:
    for i in img_ids:
        open_items.append(dict(key=f"open|describe|{i}", qtype="describe", image_id=i, kind="coco", cond="en",
                               gold="", question=P.describe_q("en"), image=path_of[i], max_new_tokens=160))
if RUN_COUNT:
    rng = random.Random(417)
    for i in img_ids:
        present = sorted({o for o in pr[(pr.image_id == i) & (pr.gold == "yes")]["question"].map(P.pope_object) if o})
        if present:
            o = rng.choice(present)
            open_items.append(dict(key=f"open|count|{i}", qtype="count_open", image_id=i, kind="coco", cond="en",
                                   gold=f"(count the {o} yourself)", probe=o,
                                   question=f"How many instances of '{o}' can you see in the image? Answer with a number.",
                                   image=path_of[i], max_new_tokens=12))
raw_open = runner.run(open_items, model, processor, f"{paths.cache}/pope_open.jsonl",
                      batch_size=max(1, BATCH_SIZE // 2), desc="open questions")
raw_open["correct"] = np.nan
sheet = E.export_review_sheet(raw_open, f"{paths.review}/01_real_photos_open_review.csv")
raw_open[["qtype", "image_id", "question", "answer"]].head(6)
'''),
    md(r'''
## 5. Text reading on real photos (TextVQA, 50 questions)
COCO photos rarely contain readable text, so text reading uses 50 photos from TextVQA (scored with the standard
VQA accuracy against 10 human answers). The paper itself notes OCR is *"rarely covered in our training data"*.
'''),
    code(r'''
if RUN_TEXTVQA:
    tv = load_textvqa_subset(paths.pope_data, n=50)
    if tv:
        tv_items = [dict(key=f"textvqa|{r['qid']}", qtype="textvqa", image_id=r["qid"], kind="textvqa", cond="en",
                         gold=r["answers"][0], answers=r["answers"],
                         question=r["question"] + P.SHORT_SUFFIX["en"], image=r["image"], max_new_tokens=16)
                    for r in tv]
        raw_tv = E.textvqa_score(runner.run(tv_items, model, processor, f"{paths.cache}/textvqa.jsonl",
                                            batch_size=BATCH_SIZE, desc="TextVQA"))
        print(f"TextVQA accuracy on {len(raw_tv)} questions: {raw_tv.vqa_acc.mean():.3f}")
        paths.table(pd.DataFrame([dict(n=len(raw_tv), vqa_accuracy=raw_tv.vqa_acc.mean())]), "01_textvqa")
        display(raw_tv[["question", "answer", "gold", "vqa_acc"]].head(8))
'''),
    md(r'''
## 6. Manual check (both members)
1. Download `MyDrive/G5_LLaVA/results/review/01_real_photos_open_review.csv` and open it in Excel or Google Sheets.
2. **Each member fills only their own columns, without looking at the other's**: `*_correct` (1 / 0.5 / 0) and
   `*_unsupported_claims` (how many things the answer states that are not in the photo).
3. Then agree on `final_correct` and `final_unsupported_claims` together, save as CSV with the same name, upload back.
4. Run the next cell: it reports agreement (Cohen's kappa) and the final scores.
'''),
    code(r'''
sheet_path = f"{paths.review}/01_real_photos_open_review.csv"
try:
    ag, t_rev = E.review_summary(sheet_path)
    print("Agreement between members:", ag)
    paths.table(t_rev, "01_real_photos_open_manual")
    display(t_rev)
except Exception as e:
    print("Review sheet not filled yet:", e)
'''),
    SYNC,
]

# ---------------------------------------------------------------------------- 02 dataset
NB02 = [
    md(r'''
# 02 - The G5 synthetic dataset (gestures, expressions, avatar cards, everyday scenes)
No GPU needed for this notebook.

**Why synthetic?** The G5 task asks for gesture, expression and everyday-scene images with *manually checked answers*.
Drawing the images from code gives **exact ground truth** for every image (which gesture, which expression, which objects,
how many, what text), balanced classes, and every skin tone for every class. Because nothing in it comes from the web,
there are no consent or licence problems.

| part | images | labels | questions (each in English **and** Urdu) |
|---|---|---|---|
| hand gestures | 48 = 8 gestures × 6 skin tones | gesture, left/right hand, tilt, background | multiple choice, open (meaning), yes/no (true + false probe) |
| facial expressions | 36 = 6 expressions × 6 skin tones | expression, glasses | multiple choice, open, yes/no |
| avatar cards | 16 | gesture **and** expression at once | two multiple-choice questions |
| everyday scenes | 40 (20 outdoor, 20 indoor) | every object + count, sign text (English or Urdu) | POPE-style yes/no (random / popular / adversarial), counting, sign reading, description |

**Link to our FYP** (*Gesture and Expression Selection for LLM-Driven VR Agents in Urdu*): the 8 gestures are the
VRChat hand-gesture set (Fist, HandOpen, FingerPoint, Victory, RockNRoll, HandGun, ThumbsUp) plus thumbs-down, and the
avatar cards show what a VR agent does (face + hand at once). `fyp_bridge/` has the shared taxonomy and 60 Urdu sentences
labelled with the gesture and expression an agent should use, which is training/test data for the FYP's
text -> gesture selection model.

**Limitation (say it in the report):** cartoon images are easier and cleaner than photos; results on them measure
*whether the model can interpret the symbol*, not real-world robustness. That is why the core task uses real COCO photos.
'''),
    SETUP,
    code(r'''
import json, collections
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from IPython.display import display
from g5llava import experiments as E, viz
REGENERATE = False   # True rebuilds every image from code (same seed -> same dataset)
if REGENERATE:
    from g5llava.synth.generate import build
    build("data/synthetic", seed=417)
ann, QS = E.load_synthetic(REPO)
A = pd.DataFrame(ann.values())
Q = pd.DataFrame(QS)
print(A.kind.value_counts().to_dict())
paths.table(Q.groupby(["kind", "qtype", "lang"]).size().unstack().reset_index(), "02_dataset_questions")
Q.groupby(["kind", "qtype", "lang"]).size().unstack()
'''),
    code(r'''
for kind, n in [("gesture", 16), ("face", 12), ("avatar", 8), ("scene", 12)]:
    sub = A[A.kind == kind].iloc[::max(1, len(A[A.kind == kind]) // n)].head(n)
    caps = []
    for _, a in sub.iterrows():
        if kind == "scene":
            caps.append(f"{a.image_id}\n{dict(a.objects)}" + (f"\nsign: {a.sign_text}" if isinstance(a.sign_text, str) else ""))
        else:
            caps.append(f"{a.image_id}")
    viz.image_grid([Image.open(p) for p in sub.path], [viz.wrap(c, 40) for c in caps], cols=4, size=2.6,
                   path=paths.fig(f"02_examples_{kind}"), title=kind)
    plt.show()
'''),
    md("### One image, all its questions (English and Urdu, with gold answers)"),
    code(r'''
iid = "scene_outdoor_04"
display(Image.open(ann[iid]["path"]).resize((320, 320)))
print(json.dumps({k: v for k, v in ann[iid].items() if k not in ("path",)}, ensure_ascii=False, indent=1))
Q[Q.image_id == iid][["qtype", "setting", "lang", "question", "gold"]]
'''),
    md(r'''
### POPE-style negatives on the synthetic scenes
Same rule as POPE: for each scene, 3 present objects (gold *yes*) and 3 absent objects (gold *no*) chosen
**randomly**, from the **most frequent** objects in the dataset, or **adversarially** from objects that often appear
together with the ones in the scene (an indoor scene with a table gets "Is there a chair?").
'''),
    code(r'''
p = Q[(Q.qtype == "pope_yn") & (Q.lang == "en")]
display(p[p.gold == "no"].groupby("setting")["probe"].agg(lambda s: s.value_counts().head(5).to_dict()))
'''),
    md("### FYP bridge: shared taxonomy and labelled Urdu sentences"),
    code(r'''
tax = json.load(open("fyp_bridge/taxonomy.json", encoding="utf-8"))
display(pd.DataFrame(tax["gestures"]))
U = pd.read_csv("fyp_bridge/urdu_utterances.csv")
display(U.head(10))
print(U.gesture.value_counts().to_dict())
print(U.expression.value_counts().to_dict())
'''),
    SYNC,
]

# ---------------------------------------------------------------------------- 03 additional work
NB03 = [
    md(r'''
# 03 - G5 additional work: gestures, expressions and everyday scenes, English vs Urdu
**Task:** use gesture, expression and everyday-scene images in the LLaVA evaluation; compare English and Urdu
instructions on the same images, using manually checked answers; report interpretation accuracy and unsupported visual claims.

Three conditions, same images and same questions:
* `en` - the question in English
* `ur` - the same question in Urdu
* `ur_ans_ur` - the Urdu question + *"جواب صرف اردو میں دیں"* (answer only in Urdu), for open and multiple-choice questions.
  This tests whether the model *follows* an Urdu instruction, not just whether it understands it.

Scoring: multiple choice, yes/no, counting and sign reading are scored automatically against exact labels
(answers in English or Urdu are both parsed). Open answers and descriptions are also scored automatically
(keyword match; CHAIR-style object hallucination), **and** exported to a sheet for the manual check.
Expected runtime on a T4: about 60-80 min in total (resumable - split it across sessions if you need to).
'''),
    SETUP,
    code(r'''
#@title Settings
BATCH_SIZE       = 8
CONDITIONS       = ("en", "ur", "ur_ans_ur")
REVIEW_PER_TYPE  = 20    # images per open-question type sent to the manual review (same images in every condition)
'''),
    IMPORTS,
    LOAD_SDPA,
    code(r'''
items = E.synthetic_items(ann, QS, conditions=CONDITIONS, tag="main")
it = pd.DataFrame(items)
display(it.groupby(["qtype", "cond"]).size().unstack(fill_value=0))
print(len(items), "model calls")
'''),
    code(r'''
#@title Run everything (resumable: if Colab disconnects, run Setup + this cell again)
raw = runner.run(items, model, processor, f"{paths.cache}/synthetic_main.jsonl", batch_size=BATCH_SIZE, desc="EN vs UR")
S = E.score(raw)
S.to_csv(f"{paths.tables}/03_all_answers_scored.csv", index=False, encoding="utf-8-sig")
print("done:", len(S))
'''),
    md("## Results\n### 1. Accuracy per task and instruction language"),
    code(r'''
acc = E.accuracy_table(S)
paths.table(acc, "03_accuracy_by_task_and_language")
display(acc.pivot_table(index="qtype", columns="cond", values="accuracy").round(3))
viz.bars_by_condition(acc, title="LLaVA-1.5-7B: English vs Urdu instructions (synthetic G5 set)",
                      path=paths.fig("03_accuracy_by_task_and_language"))
plt.show()
'''),
    md("### 2. Interpretation accuracy (gestures and expressions)"),
    code(r'''
it_tab = E.interpretation_table(S)
paths.table(it_tab.reset_index(), "03_interpretation_accuracy")
display(it_tab.round(3))
for qt in ["gesture_mcq", "expr_mcq"]:
    for c in ["en", "ur"]:
        cm, per = E.per_class(S, qt, c)
        viz.confusion(cm, title=f"{qt} - {c}", path=paths.fig(f"03_confusion_{qt}_{c}"))
        plt.show()
'''),
    md("### 3. Object hallucination on the scenes (POPE-style yes/no, exact ground truth)"),
    code(r'''
sp = S[S.qtype == "pope_yn"]
t_sp = E.pope_summary(sp, extra_cols=("cond",))
paths.table(t_sp, "03_synthetic_pope_by_language")
display(t_sp.round(3))
viz.pope_bars(t_sp, hue="cond", path=paths.fig("03_synthetic_pope_by_language"),
              title="Synthetic scenes: POPE-style hallucination, English vs Urdu")
plt.show()
'''),
    md(r'''
### 4. Unsupported visual claims in descriptions (CHAIR, Rohrbach et al. 2018)
Every object a description mentions is checked against the exact list of objects drawn in the scene.
* **CHAIR_i** = hallucinated object mentions / all object mentions
* **CHAIR_s** = share of descriptions with at least one hallucinated object
* **coverage** = share of the real objects that the description mentions
'''),
    code(r'''
t_chair, chair_per = E.chair_table(S, ann)
paths.table(t_chair, "03_unsupported_claims_chair")
display(t_chair.round(3))
chair_per.to_csv(f"{paths.tables}/03_chair_per_description.csv", index=False, encoding="utf-8-sig")
from collections import Counter
for c, g in chair_per.groupby("cond"):
    print(c, "most invented objects:", Counter(o for h in g.hallucinated for o in h).most_common(8))
'''),
    md("### 5. Counting and reading signs (English and Urdu signs)"),
    code(r'''
d = S[S.qtype.isin(["count", "text_read"])].copy()
d["sign_lang"] = d.image_id.map(lambda i: ann[i].get("sign_lang"))
t_cr = d.groupby(["qtype", "sign_lang", "cond"], dropna=False)["correct"].agg(["mean", "size"]).reset_index()
paths.table(t_cr, "03_counting_and_text_reading")
display(t_cr.round(3))
'''),
    md("### 6. Does the model answer in Urdu when asked in Urdu? (language following)"),
    code(r'''
lf = (S[S.qtype.isin(E.OPEN_TYPES + E.MCQ_TYPES)]
      .groupby(["qtype", "cond"])["answered_in_urdu"].mean().unstack().round(3))
paths.table(lf.reset_index(), "03_language_following")
display(lf)
'''),
    md("### 7. Robustness and bias checks (free - computed from the same answers)"),
    code(r'''
bias = E.bias_table(S, ann)
paths.table(bias.reset_index(), "03_accuracy_by_skin_tone")
print("Accuracy by skin tone (0 = lightest ... 5 = darkest):"); display(bias.round(2))
hand, tilt = E.gesture_attr_table(S, ann)
print("Gesture MCQ accuracy: left vs right hand"); display(hand.round(2))
print("Gesture MCQ accuracy: tilted more than 8 degrees?"); display(tilt.round(2))
'''),
    md("### 8. Representative failures"),
    code(r'''
def gallery(df, title, name, n=8):
    df = df.head(n)
    viz.image_grid([Image.open(ann[i]["path"]) for i in df.image_id],
                   [viz.wrap(f"[{c}] true: {g}\nmodel: {a}", 45) for c, g, a in zip(df.cond, df.gold, df.answer)],
                   cols=4, size=3, path=paths.fig(name), title=title)
    plt.show()
gallery(S[(S.qtype == "gesture_mcq") & (S.correct == False)].sample(frac=1, random_state=0), "Wrong gesture answers", "03_fail_gesture")
gallery(S[(S.qtype == "expr_mcq") & (S.correct == False)].sample(frac=1, random_state=0), "Wrong expression answers", "03_fail_expr")
hal = chair_per[chair_per.hallucinated.map(len) > 0].merge(S[["key", "answer", "gold"]], on="key")
gallery(hal, "Descriptions with invented objects", "03_fail_describe")
'''),
    md(r'''
## Manual check of the open answers (required: "manually checked answers")
The next cell writes `results/review/03_open_answers_review.csv` with `REVIEW_PER_TYPE` images per open-question type,
the **same images in all three conditions**, so English and Urdu are compared on identical inputs.
The automatic score and the automatically detected invented objects are included to speed up checking,
but each member must judge every row independently:

* `talha_correct` / `anique_correct`: **1** = correct interpretation, **0.5** = partly, **0** = wrong
  (for an Urdu answer, judge the meaning, not the spelling)
* `talha_unsupported_claims` / `anique_unsupported_claims`: number of statements not supported by the image
  (invented objects, wrong colours or counts, made-up text)
* then agree on `final_correct` and `final_unsupported_claims`, upload the CSV back to the same folder and run the cell after.
'''),
    code(r'''
rng = random.Random(417)
keep = []
for qt, kind in [("gesture_open", "gesture"), ("expr_open", "face"), ("describe", "scene")]:
    ids = sorted({a["image_id"] for a in ann.values() if a["kind"] == kind})
    keep += [(qt, i) for i in rng.sample(ids, min(REVIEW_PER_TYPE, len(ids)))]
keep = set(keep)
R = S[[(q, i) in keep for q, i in zip(S.qtype, S.image_id)]].sort_values(["qtype", "image_id", "cond"])
hall = dict(zip(chair_per.key, chair_per.hallucinated.map(", ".join)))
sheet = E.export_review_sheet(R, f"{paths.review}/03_open_answers_review.csv", hall)
sheet.groupby(["qtype", "cond"]).size().unstack()
'''),
    code(r'''
#@title After both members filled the sheet: agreement + final interpretation accuracy and unsupported claims
try:
    ag, t_rev = E.review_summary(f"{paths.review}/03_open_answers_review.csv")
    print("Agreement:", json.dumps(ag, indent=1))
    paths.table(t_rev, "03_manual_review_final")
    display(t_rev.round(3))
except Exception as e:
    print("Not filled yet:", e)
'''),
    SYNC,
]

# ---------------------------------------------------------------------------- 04 ablations
NB04 = [
    md(r'''
# 04 - Ablations
Each ablation changes **one** thing and keeps everything else fixed (same model, same greedy decoding, same images).

| # | what changes | data | question it answers |
|---|---|---|---|
| A1 | short-answer instruction on / off | 20 POPE photos + synthetic scenes | does the prompt format change hallucination and the yes-bias? |
| A2 | image resolution: 336 (native) / 112 / 56 px | synthetic set | how much do the paper's 'high-resolution details' matter? |
| A3 | question language EN / UR | 20 POPE photos | is the Urdu drop also there on real photos? |
| A4 | 'answer in Urdu' instruction | from notebook 03 | does the model follow the language instruction? |
| A5 | 4-bit vs 8-bit (optional) | small subset | what does quantisation cost? |

Runtime about 30-40 min (A5 adds about 10 min). Answers already computed in notebooks 01/03 are reused from the cache.
'''),
    SETUP,
    code(r'''
#@title Settings
BATCH_SIZE     = 8
N_ABL_IMAGES   = 20      # POPE photos used in A1 and A3
RUN_8BIT       = False   # A5: needs ~8 GB more loading time; set True if you have time
'''),
    IMPORTS,
    LOAD_SDPA,
    code(r'''
rows = load_pope_subset(paths.pope_data, n_images=50)
sub_ids = set(sorted({r["image_id"] for r in rows})[:N_ABL_IMAGES])
pope_cache = f"{paths.cache}/pope_real.jsonl"        # same file as notebook 01 -> reused answers
ablation_rows = []
def add_summary(name, variant, df):
    s = E.pope_summary(df.assign(setting="all")).iloc[0].to_dict() if (df.qtype == "pope_yn").all() else {}
    ablation_rows.append(dict(ablation=name, variant=variant, n=len(df), accuracy=df["correct"].mean(), **{
        k: s.get(k) for k in ("f1", "yes_ratio", "false_positives")}))
'''),
    md("## A1 - Short-answer instruction (\"Answer the question using a single word or phrase.\") on / off"),
    code(r'''
res = []
for suffix in (True, False):
    r = E.score_pope(runner.run(E.pope_items(rows, "en", suffix=suffix, image_ids=sub_ids), model, processor,
                                pope_cache, batch_size=BATCH_SIZE, desc=f"A1 real suffix={suffix}"))
    r["variant"] = "with instruction" if suffix else "bare question"
    res.append(r); add_summary("A1 prompt (real photos)", r["variant"].iloc[0], r)
    s = E.score(runner.run(E.synthetic_items(ann, QS, conditions=("en",), qtypes=("pope_yn",), tag="main" if suffix else "nosuffix",
                                             pope_suffix=suffix), model, processor, f"{paths.cache}/synthetic_main.jsonl" if suffix
                           else f"{paths.cache}/abl_nosuffix.jsonl", batch_size=BATCH_SIZE, desc=f"A1 synth suffix={suffix}"))
    add_summary("A1 prompt (synthetic scenes)", "with instruction" if suffix else "bare question", s)
a1 = E.pope_summary(pd.concat(res), extra_cols=("variant",))
paths.table(a1, "04_A1_prompt_suffix")
display(a1.round(3))
'''),
    md("## A2 - Image resolution\nDownscale to 112 or 56 px and back up to the original size, so the model gets the same input size with less detail."),
    code(r'''
QT = ("gesture_mcq", "expr_mcq", "pope_yn", "count", "text_read")
res = []
for px in (None, 112, 56):
    tag = "main" if px is None else f"res{px}"
    cache = f"{paths.cache}/synthetic_main.jsonl" if px is None else f"{paths.cache}/abl_res{px}.jsonl"
    s = E.score(runner.run(E.synthetic_items(ann, QS, conditions=("en",), qtypes=QT, tag=tag), model, processor, cache,
                           batch_size=BATCH_SIZE, transform=None if px is None else E.low_res(px), desc=f"A2 {tag}"))
    s["resolution"] = "336 (native)" if px is None else f"{px} px"
    res.append(s)
    for qt, g in s.groupby("qtype"):
        add_summary(f"A2 resolution - {qt}", s["resolution"].iloc[0], g)
a2 = pd.concat(res).groupby(["qtype", "resolution"])["correct"].mean().unstack()
paths.table(a2.reset_index(), "04_A2_resolution")
display(a2.round(3))
ex = ann["scene_outdoor_04"]["path"]
viz.image_grid([Image.open(ex)] + [E.low_res(p)(Image.open(ex).convert("RGB")) for p in (112, 56)],
               ["native", "112 px", "56 px"], cols=3, path=paths.fig("04_A2_resolution_example")); plt.show()
'''),
    md("## A3 - Urdu questions on real photos (POPE objects translated with a fixed COCO -> Urdu dictionary)"),
    code(r'''
res = []
for lang in ("en", "ur"):
    r = E.score_pope(runner.run(E.pope_items(rows, lang, suffix=True, image_ids=sub_ids), model, processor,
                                pope_cache, batch_size=BATCH_SIZE, desc=f"A3 {lang}"))
    r["variant"] = lang; res.append(r); add_summary("A3 language (real photos)", lang, r)
a3 = E.pope_summary(pd.concat(res), extra_cols=("variant",))
paths.table(a3, "04_A3_language_real_photos")
display(a3.round(3))
print("Example Urdu question:", res[1].question.iloc[0])
'''),
    md("## A4 - 'Answer only in Urdu' instruction (reuses notebook 03 answers)"),
    code(r'''
main_cache = f"{paths.cache}/synthetic_main.jsonl"
if os.path.exists(main_cache):
    S = E.score(pd.DataFrame(runner.load_cache(main_cache).values()))
    a4 = (S[S.qtype.isin(E.OPEN_TYPES + E.MCQ_TYPES) & S.cond.isin(["ur", "ur_ans_ur"])]
          .groupby(["qtype", "cond"]).agg(urdu_answers=("answered_in_urdu", "mean"), accuracy=("correct", "mean"))
          .unstack().round(3))
    paths.table(a4.reset_index(), "04_A4_answer_language")
    display(a4)
    for c in ("ur", "ur_ans_ur"):
        g = S[S.cond == c]
        ablation_rows.append(dict(ablation="A4 answer-language instruction", variant=c, n=len(g),
                                  accuracy=g["correct"].mean(), urdu_answers=g["answered_in_urdu"].mean()))
else:
    print("Run notebook 03 first.")
'''),
    md("## A5 (optional) - 4-bit vs 8-bit"),
    code(r'''
if RUN_8BIT:
    import time, torch
    sub_items = E.synthetic_items(ann, QS, conditions=("en",), qtypes=("gesture_mcq", "pope_yn"), tag="main")[:120]
    out = []
    for quant in ("4bit", "8bit"):
        model = processor = None
        model, processor = load_llava(quant=quant, attn="sdpa")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        s = E.score(runner.run([dict(i, key=i["key"] + f"|{quant}") for i in sub_items], model, processor,
                               f"{paths.cache}/abl_{quant}.jsonl", batch_size=BATCH_SIZE, desc=quant))
        out.append(dict(quant=quant, accuracy=s.correct.mean(), sec_per_answer=s.seconds.mean(),
                        peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9))
        add_summary("A5 quantisation", quant, s)
    a5 = pd.DataFrame(out); paths.table(a5, "04_A5_quantisation"); display(a5)
    model = processor = None
    model, processor = load_llava(quant="4bit", attn="sdpa")
'''),
    md("## Summary of all ablations"),
    code(r'''
summary = pd.DataFrame(ablation_rows)
paths.table(summary, "04_ablation_summary")
summary.round(3)
'''),
    SYNC,
]

# ---------------------------------------------------------------------------- 05 debugging
NB05 = [
    md(r'''
# 05 - Debugging and a look inside the model
Sanity checks that every result in the report depends on, plus the attention view of the model's internals.
Keep `docs/bug_diary.md` up to date: every real problem you hit, its cause and the fix (the report appendix needs it).
'''),
    SETUP,
    IMPORTS,
    LOAD_EAGER,
    md("## Check 1 - prompt format and the 576 image tokens"),
    code(r'''
from g5llava.attention import image_token_id, N_IMG_TOKENS
img = Image.open(ann["face_happy_0"]["path"]).convert("RGB")
prompt = build_prompt(processor, P.expr_mcq("en"))
print(repr(prompt))
x = processor(images=img, text=prompt, return_tensors="pt")
n_img = int((x["input_ids"][0] == image_token_id(model, processor)).sum())
print("pixel_values:", tuple(x["pixel_values"].shape), "| sequence length:", x["input_ids"].shape[1],
      "| image tokens:", n_img, "(expected 576 = 24 x 24 patches of 14 px at 336 px)")
assert n_img == N_IMG_TOKENS, "transformers too old: upgrade it (see setup cell)"
'''),
    md("## Check 2 - greedy decoding is deterministic"),
    code(r'''
a1 = ask(model, processor, img, P.expr_open("en"), max_new_tokens=60)
a2 = ask(model, processor, img, P.expr_open("en"), max_new_tokens=60)
print(a1); print("identical:", a1 == a2)
'''),
    md(r'''
## Check 3 - batched vs one-at-a-time answers
We batch questions (left padding) for speed. With 4-bit weights, padding can change the floating-point maths
slightly, so a few answers may differ. This measures how often - report it as a known source of variance.
'''),
    code(r'''
from g5llava.model import ask_batch
sample = E.synthetic_items(ann, QS, conditions=("en", "ur"), qtypes=("gesture_mcq", "expr_mcq", "pope_yn"), tag="dbg")
sample = random.Random(0).sample(sample, 16)
ims = [Image.open(s["image"]) for s in sample]
qs_ = [s["question"] for s in sample]
batched = ask_batch(model, processor, ims, qs_, max_new_tokens=16)
single = [ask(model, processor, im, q, max_new_tokens=16) for im, q in zip(ims, qs_)]
diff = [(q[:50], b, s) for q, b, s in zip(qs_, batched, single) if b != s]
print(f"{len(diff)} of {len(sample)} answers differ between batch and single")
pd.DataFrame(diff, columns=["question", "batched", "single"])
'''),
    md("## Check 4 - answer-parser unit tests"),
    code(r'''
import subprocess
print(subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True).stdout[-1500:])
'''),
    md("## Check 5 - answers the parser could not read (inspect them; extend the synonym lists in `g5llava/vocab.py` if needed)"),
    code(r'''
frames = []
for f in ("synthetic_main.jsonl", "pope_real.jsonl"):
    p = f"{paths.cache}/{f}"
    if os.path.exists(p):
        frames.append(pd.DataFrame(runner.load_cache(p).values()))
if frames:
    S = E.score(pd.concat(frames, ignore_index=True))
    un = S[S.unparsed]
    print(f"unparsed: {len(un)} of {len(S)} ({len(un) / len(S):.1%})")
    paths.table(S.groupby(["qtype", "cond"])["unparsed"].mean().unstack().reset_index(), "05_unparsed_rate")
    display(un[["qtype", "cond", "question", "answer"]].sample(min(15, len(un)), random_state=0) if len(un) else un)
else:
    print("Run notebooks 01 and 03 first.")
'''),
    md("## Check 6 - memory and speed"),
    code(r'''
import torch, time
torch.cuda.reset_peak_memory_stats()
t = {}
for qt, mnt in [("pope_yn", 10), ("gesture_open", 80), ("describe", 160)]:
    it_ = next(i for i in E.synthetic_items(ann, QS, conditions=("en",), qtypes=(qt,), tag="speed"))
    t0 = time.time(); a = ask(model, processor, Image.open(it_["image"]), it_["question"], max_new_tokens=mnt)
    t[qt] = dict(seconds=round(time.time() - t0, 2), answer_tokens=len(processor.tokenizer(a)["input_ids"]))
print(t); print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
paths.table(pd.DataFrame(t).T.reset_index(), "05_speed")
'''),
    md(r'''
## Inside the model: where does LLaVA look?
The 336×336 image becomes 24×24 = 576 visual tokens in the LLM's input. We take the attention from the answer tokens
to those 576 positions (mean over heads and over the middle layers) and draw it on the image.
Compare a correct answer with a hallucinated one: does the model look at the object it talks about?
*(Attention is a debugging aid, not a proof of why the model answered as it did.)*
'''),
    code(r'''
from g5llava.attention import attention_map, overlay
cases = [("gesture_thumbs_up_0", P.gesture_mcq("en")),
         ("face_surprised_1", P.expr_mcq("en")),
         ("scene_outdoor_04", P.text_q("en")),
         ("scene_indoor_07", P.count_q("en", "book")),
         ("scene_indoor_03", P.pope_yn("en", "chair") + P.SHORT_SUFFIX["en"]),   # adversarial absent object
         ("avatar_03", P.gesture_mcq("ur"))]
imgs, caps, shares = [], [], {}
for iid, q in cases:
    im = Image.open(ann[iid]["path"])
    r = attention_map(model, processor, im, q, layers="middle", max_new_tokens=24)
    imgs += [im, overlay(im, r["heatmap"])]
    caps += [viz.wrap(q, 45), viz.wrap("-> " + r["answer"], 45)]
    shares[iid] = r["image_share_per_layer"]
viz.image_grid(imgs, caps, cols=4, size=3, path=paths.fig("05_attention_maps")); plt.show()
viz.attention_share_plot(shares, path=paths.fig("05_attention_share_per_layer")); plt.show()
'''),
    code(r'''
#@title Attention on a real-photo hallucination (needs notebook 01)
p = f"{paths.cache}/pope_real.jsonl"
if os.path.exists(p):
    pope = E.score_pope(pd.DataFrame(runner.load_cache(p).values()))
    fp = pope[(pope.gold == "no") & (pope.pred == "yes")].head(3)
    imgs, caps = [], []
    for _, r0 in fp.iterrows():
        im = Image.open(r0.image)
        r = attention_map(model, processor, im, r0.question, answer=r0.answer, layers="middle")
        imgs += [im, overlay(im, r["heatmap"])]
        caps += [viz.wrap(r0.question.splitlines()[0], 45), viz.wrap("-> " + r0.answer + " (object NOT in photo)", 45)]
    if imgs:
        viz.image_grid(imgs, caps, cols=2, size=3.5, path=paths.fig("05_attention_false_positives")); plt.show()
'''),
    md("## Bug diary\nAdd every problem you meet while running these notebooks (date, symptom, cause, fix) to `docs/bug_diary.md`."),
    code(r'''
print(open("docs/bug_diary.md", encoding="utf-8").read()[:3000])
'''),
    SYNC,
]

# ---------------------------------------------------------------------------- 06 demo
NB06 = [
    md(r'''
# 06 - Gradio demo (input panel, prediction, and a view of the model's internals)
Run the cells, then open the **public `gradio.live` link** that appears (valid for 72 hours while the cell runs).
For the live demo in class: run this notebook 10 minutes before, keep the tab open.

Things to show in the 5-minute demo:
1. A thumbs-up image, English multiple choice -> correct; same question in Urdu -> compare.
2. "Is there a dog?" on a scene without a dog -> does it hallucinate? Look at the heat map.
3. An Urdu sign: "What is written on the sign?" -> the paper's multilingual-text limitation.
4. Upload your own photo of a hand gesture.
'''),
    SETUP,
    LOAD_EAGER,
    code(r'''
sys.path.insert(0, os.path.join(REPO, "app"))
from gradio_app import build_demo
demo = build_demo(model, processor)
demo.launch(share=True, debug=False)
'''),
]

NOTEBOOKS = [
    ("01_Reproduction_POPE.ipynb", NB01, "G5 LLaVA - 01 Reproduction (POPE)"),
    ("02_Synthetic_Dataset.ipynb", NB02, "G5 LLaVA - 02 Synthetic dataset"),
    ("03_Gesture_Expression_EN_vs_UR.ipynb", NB03, "G5 LLaVA - 03 Additional work EN vs UR"),
    ("04_Ablations.ipynb", NB04, "G5 LLaVA - 04 Ablations"),
    ("05_Debugging_and_Internals.ipynb", NB05, "G5 LLaVA - 05 Debugging"),
    ("06_Gradio_Demo.ipynb", NB06, "G5 LLaVA - 06 Demo"),
]


def main():
    import copy
    out = []
    for fname, cells, title in NOTEBOOKS:
        p = os.path.join(NB, fname)
        write(notebook(copy.deepcopy(cells), title), p)
        out.append(p)
        print("wrote", p)
    # combined notebook: reproduction -> new dataset -> additional work -> ablations -> debugging -> demo
    head = os.path.join(NB, "_00_header.ipynb")
    write(notebook([md(r'''
# CS-417 G5 - Visual Instruction Tuning (LLaVA): complete project notebook
**Anique Ul Hassan Khan, Muhammad Talha Rauf** - Instructor: Dr. Zirak Khan - Fall 2026

This notebook runs the whole project top to bottom on a free Colab T4 (about 3 hours in total; every model answer
is cached on Google Drive, so after a disconnect just *Run all* again and it continues).

| section | content |
|---|---|
| 01 Reproduction | LLaVA-1.5-7B 4-bit on 50 COCO photos: POPE yes/no (random / popular / adversarial), description, counting, text reading |
| 02 New dataset | the G5 synthetic gesture / expression / avatar / scene set with exact labels, and the FYP bridge |
| 03 Additional work | English vs Urdu instructions: interpretation accuracy, unsupported visual claims, manual check |
| 04 Ablations | prompt format, image resolution, language on real photos, answer-language instruction, (4 vs 8 bit) |
| 05 Debugging | sanity checks, parser tests, unparsed answers, speed/memory, attention maps |
| 06 Demo | Gradio app with attention heat map |

The same sections also exist as six separate notebooks in `notebooks/` (easier to run one per session).
''')], "header"), head)
    combine([head] + out, os.path.join(NB, "G5_LLaVA_Complete.ipynb"), "G5 LLaVA - Complete project",
            final_cells=[SYNC])
    os.remove(head)
    print("wrote", os.path.join(NB, "G5_LLaVA_Complete.ipynb"))


if __name__ == "__main__":
    main()
