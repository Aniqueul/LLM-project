"""Experiment definitions shared by the notebooks: items, scoring, tables, review sheets."""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

from . import prompts as P
from .metrics import chair, pope_table, agreement
from .parsing import (answered_in_urdu, parse_expression, parse_gesture, parse_number, parse_yes_no,
                      parse_yes_no_pope_official, text_match, vqa_accuracy)

MAX_TOKENS = dict(pope_yn=10, gesture_yn=10, expr_yn=10, gesture_mcq=16, expr_mcq=16, count=12,
                  text_read=20, gesture_open=80, expr_open=80, describe=160)
OPEN_TYPES = ("gesture_open", "expr_open", "describe")
MCQ_TYPES = ("gesture_mcq", "expr_mcq")
YN_TYPES = ("pope_yn", "gesture_yn", "expr_yn")

# Conditions of the English-vs-Urdu experiment
#   en         English question
#   ur         the same question in Urdu
#   ur_ans_ur  Urdu question + 'answer only in Urdu' (language-following test; open + MCQ only)
CONDITIONS = ("en", "ur", "ur_ans_ur")


# ------------------------------------------------------------------ paths
def find_repo_root(start=None):
    d = os.path.abspath(start or os.getcwd())
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "g5llava")) and os.path.isdir(os.path.join(d, "data")):
            return d
        d = os.path.dirname(d)
    raise FileNotFoundError("Run the setup cell first (repo not found).")


def load_synthetic(repo_root):
    root = os.path.join(repo_root, "data", "synthetic")
    ann = json.load(open(os.path.join(root, "annotations.json"), encoding="utf-8"))
    qs = [json.loads(l) for l in open(os.path.join(root, "questions.jsonl"), encoding="utf-8")]
    for a in ann:
        a["path"] = os.path.join(root, a["file"])
    return {a["image_id"]: a for a in ann}, qs


# ------------------------------------------------------------------ items
def synthetic_items(ann, questions, conditions=CONDITIONS, qtypes=None, kinds=None, image_ids=None,
                    tag="main", pope_suffix=True):
    """Turn dataset questions into runner items for the chosen conditions."""
    items = []
    for q in questions:
        if qtypes and q["qtype"] not in qtypes:
            continue
        if kinds and q["kind"] not in kinds:
            continue
        if image_ids is not None and q["image_id"] not in image_ids:
            continue
        for cond in conditions:
            lang = "en" if cond == "en" else "ur"
            if q["lang"] != lang:
                continue
            if cond == "ur_ans_ur" and q["qtype"] not in OPEN_TYPES + MCQ_TYPES:
                continue
            text = q["question"]
            if q["qtype"] == "pope_yn" and pope_suffix:
                text += P.SHORT_SUFFIX[lang]
            if cond == "ur_ans_ur":
                text += P.ANSWER_IN_URDU
            base = q["qid"].rsplit("|", 1)[0]
            items.append(dict(key=f"{tag}|{cond}|{base}", base_qid=base, cond=cond, lang=lang, tag=tag,
                              image_id=q["image_id"], kind=q["kind"], qtype=q["qtype"],
                              setting=q.get("setting"), probe=q.get("probe"), gold=q["gold"],
                              question=text, image=ann[q["image_id"]]["path"],
                              max_new_tokens=MAX_TOKENS[q["qtype"]]))
    return items


def pope_items(rows, lang="en", suffix=True, tag="pope", image_ids=None, settings=None):
    """Runner items for the real-photo POPE subset (English, or Urdu via the COCO dictionary)."""
    items = []
    for r in rows:
        if image_ids is not None and r["image_id"] not in image_ids:
            continue
        if settings and r["setting"] not in settings:
            continue
        q = r["question"] if lang == "en" else P.coco_pope_to_urdu(r["question"])
        if q is None:
            continue
        if suffix:
            q += P.SHORT_SUFFIX[lang]
        items.append(dict(key=f"{tag}|{lang}|{int(suffix)}|{r['qid']}", base_qid=r["qid"], cond=lang,
                          suffix=suffix, lang=lang, tag=tag, image_id=r["image_id"], kind="coco",
                          qtype="pope_yn", setting=r["setting"], probe=P.pope_object(r["question"]),
                          gold=r["gold"], question=q, image=r["image"], max_new_tokens=10))
    return items


# ------------------------------------------------------------------ image ablation
def low_res(px):
    """Downscale to px then back up: removes detail but keeps the input size."""
    def f(im):
        w, h = im.size
        return im.resize((px, px * h // w), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    f.__name__ = f"lowres{px}"
    return f


# ------------------------------------------------------------------ scoring
def score(df):
    """Add pred / correct / answered_in_urdu columns to a results DataFrame."""
    df = df.copy()
    preds, correct = [], []
    for _, r in df.iterrows():
        a, qt, g = r["answer"], r["qtype"], r["gold"]
        if qt in YN_TYPES:
            p = parse_yes_no(a)
            c = p == g
        elif qt in ("gesture_mcq", "gesture_open"):
            p = parse_gesture(a)[0]
            c = p == g
        elif qt in ("expr_mcq", "expr_open"):
            p = parse_expression(a)[0]
            c = p == g
        elif qt == "count":
            p = parse_number(a)
            c = p is not None and int(p) == int(g)
        elif qt == "text_read":
            p = None
            c = text_match(a, g)
        else:  # describe: scored by CHAIR / manual review
            p, c = None, np.nan
        preds.append(p)
        correct.append(c)
    df["pred"] = preds
    df["correct"] = correct
    df["answered_in_urdu"] = df["answer"].map(answered_in_urdu)
    df["unparsed"] = df["pred"].isna() & df["qtype"].isin(YN_TYPES + MCQ_TYPES + ("gesture_open", "expr_open", "count"))
    if "qtype" in df and (df["qtype"] == "pope_yn").any():
        df["pred_pope_official"] = df["answer"].map(parse_yes_no_pope_official)
    return df


def accuracy_table(df, by=("qtype", "cond")):
    d = df[df["qtype"] != "describe"]
    t = d.groupby(list(by)).agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                unparsed=("unparsed", "mean"),
                                urdu_answers=("answered_in_urdu", "mean"),
                                sec_per_answer=("seconds", "mean")).reset_index()
    return t


def interpretation_table(df):
    """'Interpretation accuracy' for gestures and expressions (G5 additional work)."""
    d = df[df["qtype"].isin(["gesture_mcq", "gesture_open", "expr_mcq", "expr_open", "gesture_yn", "expr_yn"])]
    t = d.pivot_table(index="qtype", columns="cond", values="correct", aggfunc="mean")
    return t.reindex(columns=[c for c in CONDITIONS if c in t.columns])


def per_class(df, qtype, cond):
    d = df[(df["qtype"] == qtype) & (df["cond"] == cond)]
    cm = pd.crosstab(d["gold"], d["pred"].fillna("(unparsed)"), dropna=False)
    acc = d.groupby("gold")["correct"].mean().rename("accuracy")
    return cm, acc


def chair_table(df, ann):
    rows, per_rows = [], []
    d = df[df["qtype"] == "describe"]
    for cond, g in d.groupby("cond"):
        gold = [list(ann[i]["objects"]) for i in g["image_id"]]
        s, per = chair(list(g["answer"]), gold)
        s.update(cond=cond, urdu_answers=g["answer"].map(answered_in_urdu).mean())
        rows.append(s)
        for (_, r), p in zip(g.iterrows(), per):
            per_rows.append(dict(key=r["key"], cond=cond, image_id=r["image_id"], **p))
    return pd.DataFrame(rows), pd.DataFrame(per_rows)


def bias_table(df, ann, qtypes=("gesture_mcq", "expr_mcq")):
    """Accuracy by skin tone (index into SKIN_TONES, light -> dark). LLaVA inherits biases
    from CLIP and Vicuna (paper, Appendix A); this checks one of them on our data."""
    d = df[df["qtype"].isin(qtypes) & df["kind"].isin(["gesture", "face"])].copy()
    d["skin_tone"] = d["image_id"].map(lambda i: ann[i]["attrs"].get("skin"))
    return d.pivot_table(index="skin_tone", columns=["qtype", "cond"], values="correct", aggfunc="mean")


def gesture_attr_table(df, ann):
    d = df[(df["qtype"] == "gesture_mcq") & (df["kind"] == "gesture")].copy()
    d["hand"] = d["image_id"].map(lambda i: ann[i]["attrs"]["hand"])
    d["tilt_abs>8"] = d["image_id"].map(lambda i: abs(ann[i]["attrs"]["tilt"]) > 8)
    return (d.groupby(["cond", "hand"])["correct"].mean().unstack(),
            d.groupby(["cond", "tilt_abs>8"])["correct"].mean().unstack())


# ------------------------------------------------------------------ POPE on real photos
def score_pope(df):
    df = df.copy()
    df["pred"] = df["answer"].map(parse_yes_no)
    df["pred_pope_official"] = df["answer"].map(parse_yes_no_pope_official)
    df["correct"] = df["pred"] == df["gold"]
    df["answered_in_urdu"] = df["answer"].map(answered_in_urdu)
    return df


def pope_summary(df, extra_cols=()):
    t = pope_table(df, list(extra_cols) + ["setting"])
    off = pope_table(df.assign(pred=df["pred_pope_official"]), list(extra_cols) + ["setting"])
    t["f1_official_parser"] = off["f1"].values
    return t


# ------------------------------------------------------------------ manual review
REVIEW_COLS = ["talha_correct", "talha_unsupported_claims", "anique_correct", "anique_unsupported_claims",
               "final_correct", "final_unsupported_claims", "notes"]


def export_review_sheet(df, path, auto_hallucinated=None):
    """CSV for the manual check. Each member fills their own two columns independently,
    then you agree on the final columns together.
      *_correct: 1 = right, 0.5 = partly right, 0 = wrong
      *_unsupported_claims: number of things the answer states that are NOT in the image"""
    cols = ["key", "cond", "kind", "qtype", "image_id", "gold", "question", "answer"]
    out = df[[c for c in cols if c in df.columns]].copy()
    out["auto_correct"] = df["correct"] if "correct" in df else np.nan
    if auto_hallucinated is not None:
        out["auto_hallucinated_objects"] = out["key"].map(auto_hallucinated)
    for c in REVIEW_COLS:
        out[c] = ""
    if os.path.exists(path):
        old = pd.read_csv(path, dtype=str).set_index("key")
        for c in REVIEW_COLS:
            if c in old:
                out[c] = out["key"].map(old[c]).fillna("")
        print("Kept existing manual labels from", path)
    out.to_csv(path, index=False, encoding="utf-8-sig")   # utf-8-sig so Excel shows Urdu correctly
    print(f"Review sheet: {path} ({len(out)} rows)")
    return out


def review_summary(path):
    """Read a filled review sheet; return agreement between members and final scores."""
    d = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    ag = {
        "correct": agreement(d["talha_correct"], d["anique_correct"]),
        "unsupported_claims": agreement(d["talha_unsupported_claims"], d["anique_unsupported_claims"]),
    }
    num = lambda s: pd.to_numeric(s, errors="coerce")
    d["final_correct_n"] = num(d["final_correct"]).fillna((num(d["talha_correct"]) + num(d["anique_correct"])) / 2)
    d["final_unsupported_n"] = num(d["final_unsupported_claims"]).fillna(
        (num(d["talha_unsupported_claims"]) + num(d["anique_unsupported_claims"])) / 2)
    d["has_unsupported"] = d["final_unsupported_n"] > 0
    t = d.groupby(["qtype", "cond"]).agg(n=("key", "size"), labelled=("final_correct_n", "count"),
                                         interpretation_accuracy=("final_correct_n", "mean"),
                                         unsupported_per_answer=("final_unsupported_n", "mean"),
                                         answers_with_unsupported=("has_unsupported", "mean")).reset_index()
    return ag, t


def textvqa_score(df):
    df = df.copy()
    df["vqa_acc"] = [vqa_accuracy(a, g) for a, g in zip(df["answer"], df["answers"])]
    return df
