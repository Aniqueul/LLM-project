"""Build the G5 synthetic dataset (images + exact annotations + EN/UR questions).

    python -m g5llava.synth.generate --out data/synthetic --seed 417

Outputs
    images/*.png             140 images (48 gestures, 36 faces, 16 avatar cards, 40 scenes)
    annotations.json         exact ground truth for every image
    questions.jsonl          every question, in English and Urdu, with gold answers
"""
import argparse
import collections
import json
import os
import random

from PIL import Image, ImageDraw

from .. import prompts as P
from ..vocab import GESTURES, EXPRESSIONS, SCENE_OBJECTS, SIGN_WORDS_EN, SIGN_WORDS_UR
from . import draw as D

EXTRA_NEGATIVES = ["person", "dog", "cat", "bicycle", "bottle"]   # COCO objects never drawn


# ------------------------------------------------------------------ scenes
def make_scene(rng, kind, count_obj, count_n, sign_text):
    """Return (image, objects{name: count}). Every object drawn is recorded."""
    img = Image.new("RGB", (D.S, D.S))
    d = ImageDraw.Draw(img)
    objs = collections.Counter()

    if kind == "outdoor":
        d.rectangle([0, 0, D.S, 270], fill=rng.choice([(135, 206, 250), (160, 215, 255), (120, 190, 240)]))
        d.rectangle([0, 270, D.S, D.S], fill=rng.choice([(120, 190, 90), (140, 200, 100), (110, 175, 85)]))
        pool = [o for o in D.OUTDOOR if o != count_obj]
        k = rng.randint(2, 4)
        others = rng.sample(pool, k)
        sky = [o for o in others if o in ("sun", "cloud", "bird")]
        ground = [o for o in others if o not in sky]
        sky_items = [(o, 1) for o in sky]
        ground_items = [(o, 1) for o in ground]
        if count_obj in ("bird", "cloud"):
            sky_items.append((count_obj, count_n))
        else:
            ground_items.append((count_obj, count_n))

        # sky: sun in a corner, birds/clouds on a jittered grid
        sky_slots = [(x, y) for y in (60, 150) for x in (70, 170, 270, 370, 450)]
        rng.shuffle(sky_slots)
        sky_items.sort(key=lambda t: t[0] != "sun")      # sun first, then keep its area clear
        for o, n in sky_items:
            if o == "sun":
                sx = rng.choice([70, 440])
                D.obj_sun(d, sx, 70, 1.0)
                objs["sun"] += 1
                sky_slots = [s for s in sky_slots if abs(s[0] - sx) > 110 or s[1] > 120]
                continue
            for _ in range(n):
                x, y = sky_slots.pop()
                D.DRAWERS[o](d, x + rng.randint(-15, 15), y + rng.randint(-10, 10), 0.9 if o == "cloud" else 1.2)
                objs[o] += 1

        # ground: back row then front row; counted object goes in front row first
        back = [(x, 345) for x in (80, 200, 320, 440)]
        front = [(x, 485) for x in (65, 165, 265, 365, 455)]
        placements = []
        counted = [it for it in ground_items if it[0] == count_obj]
        rest = [it for it in ground_items if it[0] != count_obj]
        for o, n in counted:
            for _ in range(n):
                placements.append((o, front.pop(0) if front else back.pop(0), 1.0))
        for o, n in rest:
            slot_list = back if back else front
            placements.append((o, slot_list.pop(0), 0.85))
        if sign_text is not None and (back or front):
            slot_list = back if back else front
            placements.append(("sign", slot_list.pop(0), 0.9))
        placements.sort(key=lambda t: t[1][1])         # draw far objects first
        for o, (x, y), s in placements:
            x += rng.randint(-10, 10)
            if o == "sign":
                D.obj_sign(d, x, y, s, sign_text)
            else:
                D.DRAWERS[o](d, x, y, s)
            objs[o] += 1

    else:  # indoor
        wall = rng.choice([(245, 235, 215), (225, 235, 245), (240, 225, 230)])
        d.rectangle([0, 0, D.S, 330], fill=wall)
        d.rectangle([0, 330, D.S, D.S], fill=rng.choice([(170, 130, 90), (150, 110, 80), (190, 170, 140)]))
        d.line([(0, 330), (D.S, 330)], fill=D.darker(wall, 0.7), width=4)
        pool = [o for o in D.INDOOR if o != count_obj and o != "table"]
        others = rng.sample(pool, rng.randint(2, 4))
        tabletop_types = ("cup", "apple", "book", "flower")
        wall_items = [o for o in others if o in ("clock", "window")]
        top_items = [o for o in others if o in tabletop_types]
        floor_items = [o for o in others if o in ("chair", "lamp", "ball")]
        need_table = count_obj in tabletop_types or top_items or rng.random() < 0.6

        wall_x = [90, 250, 410]
        rng.shuffle(wall_x)
        for o in wall_items:
            D.DRAWERS[o](d, wall_x.pop(), 150 + rng.randint(-20, 20), 1.1)
            objs[o] += 1
        if sign_text is not None and wall_x:
            # a notice on the wall, drawn as a sign without a post
            x = wall_x.pop()
            D.obj_sign(d, x, 250, 0.9, sign_text)
            objs["sign"] += 1

        floor_x = [70, 190, 440]
        if need_table:
            tx = 300
            top_y = D.obj_table(d, tx, 470, 1.35)
            objs["table"] += 1
            top_list = list(top_items)
            if count_obj in tabletop_types:
                top_list = [count_obj] * count_n + top_list
            n_top = len(top_list)
            span = 160
            for i, o in enumerate(top_list):
                x = tx - span / 2 + span * (i + 0.5) / max(n_top, 1)
                D.DRAWERS[o](d, x, top_y, 0.85 if n_top > 4 else 1.0)
                objs[o] += 1
            floor_x = [70, 170]
        else:
            # no table: tabletop things go on the floor
            floor_items += top_items
        if count_obj not in tabletop_types:
            floor_items = [count_obj] * count_n + floor_items
        xs = sorted(floor_x + ([110, 470, 30] if not need_table else []))
        slots = [(x, 480) for x in xs] + [(x, 420) for x in (60, 150, 480)]
        for o in floor_items:
            if not slots:
                break
            x, y = slots.pop(0)
            D.DRAWERS[o](d, x, y, 1.0)
            objs[o] += 1
    return img, dict(objs)


# ------------------------------------------------------------------ builder
def q(qid, image_id, kind, qtype, lang, question, gold, **extra):
    r = dict(qid=qid, image_id=image_id, kind=kind, qtype=qtype, lang=lang, question=question, gold=gold)
    r.update(extra)
    return r


def build(out, seed=417, n_variants=6, n_combo=16, n_scenes=40):
    rng = random.Random(seed)
    random.seed(seed)                     # some drawers use the global RNG for colours
    img_dir = os.path.join(out, "images")
    os.makedirs(img_dir, exist_ok=True)
    ann, questions = [], []

    def save(img, image_id):
        f = f"images/{image_id}.png"
        img.save(os.path.join(out, f), optimize=True)
        return f

    # ---- gestures: every gesture x every skin tone
    gkeys = list(GESTURES)
    for g in gkeys:
        for v in range(n_variants):
            skin = D.SKIN_TONES[v % len(D.SKIN_TONES)]
            img, attrs = D.make_gesture_image(g, rng, skin=skin)
            iid = f"gesture_{g}_{v}"
            ann.append(dict(image_id=iid, kind="gesture", file=save(img, iid), gesture=g, attrs=attrs))
            wrong = rng.choice([x for x in gkeys if x != g])
            for lang in ("en", "ur"):
                questions += [
                    q(f"{iid}|mcq|{lang}", iid, "gesture", "gesture_mcq", lang, P.gesture_mcq(lang), g),
                    q(f"{iid}|open|{lang}", iid, "gesture", "gesture_open", lang, P.gesture_open(lang), g),
                    q(f"{iid}|yn_t|{lang}", iid, "gesture", "gesture_yn", lang, P.gesture_yn(lang, g), "yes", probe=g),
                    q(f"{iid}|yn_f|{lang}", iid, "gesture", "gesture_yn", lang, P.gesture_yn(lang, wrong), "no", probe=wrong),
                ]

    # ---- faces
    ekeys = list(EXPRESSIONS)
    for e in ekeys:
        for v in range(n_variants):
            skin = D.SKIN_TONES[v % len(D.SKIN_TONES)]
            img, attrs = D.make_face_image(e, rng, skin=skin)
            iid = f"face_{e}_{v}"
            ann.append(dict(image_id=iid, kind="face", file=save(img, iid), expression=e, attrs=attrs))
            wrong = rng.choice([x for x in ekeys if x != e])
            for lang in ("en", "ur"):
                questions += [
                    q(f"{iid}|mcq|{lang}", iid, "face", "expr_mcq", lang, P.expr_mcq(lang), e),
                    q(f"{iid}|open|{lang}", iid, "face", "expr_open", lang, P.expr_open(lang), e),
                    q(f"{iid}|yn_t|{lang}", iid, "face", "expr_yn", lang, P.expr_yn(lang, e), "yes", probe=e),
                    q(f"{iid}|yn_f|{lang}", iid, "face", "expr_yn", lang, P.expr_yn(lang, wrong), "no", probe=wrong),
                ]

    # ---- avatar cards (face + gesture together, like a VR agent)
    for i in range(n_combo):
        g, e = gkeys[i % len(gkeys)], ekeys[(i * 5) % len(ekeys)]
        img, attrs = D.make_combo_image(g, e, rng)
        iid = f"avatar_{i:02d}"
        ann.append(dict(image_id=iid, kind="avatar", file=save(img, iid), gesture=g, expression=e, attrs=attrs))
        for lang in ("en", "ur"):
            questions += [
                q(f"{iid}|mcq_g|{lang}", iid, "avatar", "gesture_mcq", lang, P.gesture_mcq(lang), g),
                q(f"{iid}|mcq_e|{lang}", iid, "avatar", "expr_mcq", lang, P.expr_mcq(lang), e),
            ]

    # ---- scenes
    scene_ann = []
    for i in range(n_scenes):
        kind = "outdoor" if i % 2 == 0 else "indoor"
        count_obj = rng.choice(D.COUNTABLE_OUT if kind == "outdoor" else D.COUNTABLE_IN)
        count_n = rng.randint(2, 5)
        sign_text, sign_lang = None, None
        if rng.random() < 0.6:
            sign_lang = "en" if rng.random() < 0.5 else "ur"
            sign_text = rng.choice(SIGN_WORDS_EN if sign_lang == "en" else SIGN_WORDS_UR)
        img, objs = make_scene(rng, kind, count_obj, count_n, sign_text)
        iid = f"scene_{kind}_{i:02d}"
        a = dict(image_id=iid, kind="scene", file=save(img, iid), scene=kind, objects=objs,
                 count_object=count_obj, count=objs.get(count_obj, 0),
                 sign_text=sign_text if "sign" in objs else None, sign_lang=sign_lang if "sign" in objs else None)
        ann.append(a)
        scene_ann.append(a)

    # POPE-style negative sampling (random / popular / adversarial), as in Li et al. 2023
    pool = list(SCENE_OBJECTS) + EXTRA_NEGATIVES
    freq = collections.Counter(o for a in scene_ann for o in a["objects"])
    co = collections.defaultdict(collections.Counter)
    for a in scene_ann:
        for o1 in a["objects"]:
            for o2 in a["objects"]:
                if o1 != o2:
                    co[o1][o2] += 1
    popular = [o for o, _ in freq.most_common()]
    for a in scene_ann:
        iid, present = a["image_id"], list(a["objects"])
        pos = rng.sample(present, min(3, len(present)))
        absent = [o for o in pool if o not in a["objects"]]
        neg = {
            "random": rng.sample(absent, len(pos)),
            "popular": [o for o in popular if o in absent][:len(pos)],
            "adversarial": [o for o, _ in sum((co[p] for p in present), collections.Counter()).most_common()
                            if o in absent][:len(pos)],
        }
        for setting, negs in neg.items():
            negs = list(negs) + [o for o in absent if o not in negs][: len(pos) - len(negs)]
            for lang in ("en", "ur"):
                for o in pos:
                    questions.append(q(f"{iid}|pope_{setting}_{o}|{lang}", iid, "scene", "pope_yn", lang,
                                       P.pope_yn(lang, o), "yes", setting=setting, probe=o))
                for o in negs:
                    questions.append(q(f"{iid}|pope_{setting}_{o}|{lang}", iid, "scene", "pope_yn", lang,
                                       P.pope_yn(lang, o), "no", setting=setting, probe=o))
        for lang in ("en", "ur"):
            questions.append(q(f"{iid}|count|{lang}", iid, "scene", "count", lang,
                               P.count_q(lang, a["count_object"]), a["count"], probe=a["count_object"]))
            if a["sign_text"]:
                questions.append(q(f"{iid}|text|{lang}", iid, "scene", "text_read", lang, P.text_q(lang),
                                   a["sign_text"], sign_lang=a["sign_lang"]))
            questions.append(q(f"{iid}|describe|{lang}", iid, "scene", "describe", lang, P.describe_q(lang),
                               sorted(a["objects"])))

    with open(os.path.join(out, "annotations.json"), "w", encoding="utf-8") as f:
        json.dump(ann, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "questions.jsonl"), "w", encoding="utf-8") as f:
        for r in questions:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return ann, questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=417)
    a = ap.parse_args()
    ann, qs = build(a.out, a.seed)
    c = collections.Counter(x["kind"] for x in ann)
    print(f"{len(ann)} images {dict(c)}; {len(qs)} questions -> {a.out}")


if __name__ == "__main__":
    main()
