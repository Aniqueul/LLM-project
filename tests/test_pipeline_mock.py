"""End-to-end check of the evaluation pipeline with a fake model (no GPU needed)."""
import random

import pandas as pd

import g5llava.runner as runner
from g5llava import experiments as E
from g5llava import viz


def fake_ask_batch(model, processor, images, questions, max_new_tokens=32):
    rng = random.Random(len(questions[0]))
    out = []
    for q in questions:
        if "Is there" in q or "کیا" in q:
            out.append(rng.choice(["Yes", "No", "جی ہاں", "نہیں"]))
        elif "How many" in q or "کتنے" in q or "کتنی" in q:
            out.append(rng.choice(["3", "two", "چار"]))
        elif "gesture" in q or "اشارہ" in q:
            out.append(rng.choice(["thumbs up", "open palm", "انگوٹھا اوپر", "victory sign"]))
        elif "expression" in q or "emotion" in q or "تاثر" in q or "جذبے" in q:
            out.append(rng.choice(["happy", "sad", "حیران"]))
        elif "written" in q or "لکھا" in q:
            out.append("BAKERY")
        else:
            out.append("A house, a tree and a dog under the sun. تصویر میں ایک گھر ہے")
    return out


def test_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ask_batch", fake_ask_batch)
    root = E.find_repo_root(__file__)
    ann, qs = E.load_synthetic(root)
    ids = {"gesture_thumbs_up_0", "face_sad_1", "avatar_03", "scene_outdoor_04", "scene_indoor_07"}
    items = E.synthetic_items(ann, qs, image_ids=ids)
    assert {i["cond"] for i in items} == {"en", "ur", "ur_ans_ur"}
    cache = str(tmp_path / "cache.jsonl")
    df = runner.run(items, None, None, cache, batch_size=4)
    assert len(df) == len(items)
    df2 = runner.run(items, None, None, cache)            # resume: nothing re-run
    assert len(df2) == len(items)
    s = E.score(df)
    acc = E.accuracy_table(s)
    assert {"qtype", "cond", "accuracy"} <= set(acc.columns)
    E.interpretation_table(s)
    ct, per = E.chair_table(s, ann)
    assert (ct["chair_s"] > 0).all()                     # fake answer mentions a dog
    E.bias_table(s, ann)
    E.gesture_attr_table(s, ann)
    pope = s[s.qtype == "pope_yn"]
    t = E.pope_summary(pope, extra_cols=("cond",))
    assert set(t["setting"]) == {"random", "popular", "adversarial"}
    hall = dict(zip(per["key"], per["hallucinated"].map(", ".join)))
    sheet = str(tmp_path / "review.csv")
    rev = E.export_review_sheet(s[s.qtype.isin(E.OPEN_TYPES)], sheet, hall)
    rev["talha_correct"] = 1
    rev["anique_correct"] = [1, 0] * (len(rev) // 2) + [1] * (len(rev) % 2)
    rev["talha_unsupported_claims"] = 0
    rev["anique_unsupported_claims"] = 1
    rev.to_csv(sheet, index=False, encoding="utf-8-sig")
    E.export_review_sheet(s[s.qtype.isin(E.OPEN_TYPES)], sheet, hall)   # keeps labels
    ag, tab = E.review_summary(sheet)
    assert ag["correct"]["n"] == len(rev)
    viz.bars_by_condition(acc, path=str(tmp_path / "a.png"))
    viz.pope_bars(t, hue="cond", path=str(tmp_path / "p.png"))
    cm, _ = E.per_class(s, "gesture_mcq", "en")
    viz.confusion(cm, path=str(tmp_path / "c.png"))
