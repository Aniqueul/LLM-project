"""Metrics: POPE yes/no scores, hallucination (CHAIR-style), agreement between annotators."""
import re

import pandas as pd

from .parsing import norm_ur
from .vocab import DISTRACTOR_OBJECTS, SCENE_OBJECTS


def pope_scores(gold, pred):
    """gold, pred: lists of 'yes'/'no' (pred may contain 'unknown', counted as wrong).
    Returns the numbers reported in the POPE paper plus the false-positive count."""
    tp = sum(g == "yes" and p == "yes" for g, p in zip(gold, pred))
    tn = sum(g == "no" and p == "no" for g, p in zip(gold, pred))
    fp = sum(g == "no" and p == "yes" for g, p in zip(gold, pred))
    fn = sum(g == "yes" and p == "no" for g, p in zip(gold, pred))
    unk = sum(p not in ("yes", "no") for p in pred)
    n = len(gold)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn + sum(g == "yes" and p not in ("yes", "no") for g, p in zip(gold, pred))) if n else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n_absent = sum(g == "no" for g in gold)
    return dict(
        n=n,
        accuracy=(tp + tn) / n if n else 0.0,
        precision=prec,
        recall=rec,
        f1=f1,
        yes_ratio=sum(p == "yes" for p in pred) / n if n else 0.0,
        false_positives=fp,                                   # 'yes' to an ABSENT object = hallucination
        fp_rate_absent=fp / n_absent if n_absent else 0.0,
        unknown=unk,
    )


def pope_table(df, group_cols, gold_col="gold", pred_col="pred"):
    rows = []
    for keys, g in df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        r = dict(zip(group_cols, keys))
        r.update(pope_scores(list(g[gold_col]), list(g[pred_col])))
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ hallucination in descriptions
def _vocab():
    v = {}
    for k, d in SCENE_OBJECTS.items():
        v[k] = (d["syn_en"], d["syn_ur"])
    for k, d in DISTRACTOR_OBJECTS.items():
        v[k] = (d["syn_en"], d["syn_ur"])
    return v


VOCAB = _vocab()


def mentioned_objects(text):
    """Objects from our vocabulary mentioned in a description (English or Urdu).
    Negated mentions in English ('there is no dog') are ignored."""
    t = norm_ur(text or "").lower()
    found = set()
    for obj, (en, ur) in VOCAB.items():
        for s in en:
            for m in re.finditer(r"(?<![a-z])" + re.escape(s.lower()) + r"(?![a-z])", t):
                before = t[max(0, m.start() - 25):m.start()]
                if re.search(r"\b(no|not|without|nor|absence of)\b[^.]*$", before):
                    continue
                found.add(obj)
        tw = " " + re.sub(r"[^؀-ۿ]+", " ", t) + " "
        for s in ur:
            if " " + norm_ur(s) + " " in tw or (len(s) > 3 and norm_ur(s) in tw):
                found.add(obj)
    return found


def chair(descriptions, gold_objects):
    """CHAIR (Rohrbach et al., 2018) adapted to our synthetic scenes.
    CHAIR_i = hallucinated object mentions / all object mentions
    CHAIR_s = share of descriptions with at least one hallucinated object
    coverage = share of ground-truth objects that the description mentions."""
    tot_m = tot_h = n_h = 0
    cov = []
    per = []
    for desc, gold in zip(descriptions, gold_objects):
        m = mentioned_objects(desc)
        gold = set(gold)
        h = m - gold
        tot_m += len(m)
        tot_h += len(h)
        n_h += bool(h)
        cov.append(len(m & gold) / len(gold) if gold else 0.0)
        per.append(dict(mentioned=sorted(m), hallucinated=sorted(h)))
    n = len(descriptions)
    return dict(
        n=n,
        chair_i=tot_h / tot_m if tot_m else 0.0,
        chair_s=n_h / n if n else 0.0,
        coverage=sum(cov) / n if n else 0.0,
        mean_objects_mentioned=tot_m / n if n else 0.0,
    ), per


# ------------------------------------------------------------------ inter-annotator agreement
def agreement(a, b):
    """Percent agreement and Cohen's kappa between two annotators' labels."""
    from sklearn.metrics import cohen_kappa_score
    pairs = [(x, y) for x, y in zip(a, b) if pd.notna(x) and pd.notna(y) and str(x) != "" and str(y) != ""]
    if not pairs:
        return dict(n=0, percent_agreement=None, cohen_kappa=None)
    xa, xb = zip(*pairs)
    xa, xb = [str(x) for x in xa], [str(y) for y in xb]
    pa = sum(x == y for x, y in zip(xa, xb)) / len(xa)
    try:
        k = cohen_kappa_score(xa, xb)
    except Exception:
        k = None
    return dict(n=len(xa), percent_agreement=pa, cohen_kappa=k)
