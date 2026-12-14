"""POPE benchmark subset (Li et al., EMNLP 2023, 'Evaluating Object Hallucination in Large
Vision-Language Models'), loaded from the Hugging Face hub copy `lmms-lab/POPE`.

POPE asks 'Is there a <object> in the image?' about COCO val2014 images. Half of the
objects are present (answer yes) and half are absent (answer no). Absent objects are
sampled three ways:
  random       - any COCO class not in the image
  popular      - the most frequent COCO classes not in the image
  adversarial  - classes that often co-occur with the objects in the image
"""
import json
import os
import random


def _col(cols, *names):
    for n in names:
        if n in cols:
            return n
    raise KeyError(f"none of {names} in dataset columns {cols}")


def load_pope_subset(out_dir, n_images=50, seed=417, dataset_id="lmms-lab/POPE", split="test"):
    """Pick n_images COCO images that appear in all three POPE settings, save the images
    as JPEG and the questions as JSONL. Safe to call again: it reuses the saved files."""
    qpath = os.path.join(out_dir, "pope_questions.jsonl")
    if os.path.exists(qpath):
        rows = [json.loads(l) for l in open(qpath, encoding="utf-8")]
        print(f"POPE subset already saved: {len(rows)} questions, "
              f"{len({r['image_id'] for r in rows})} images ({out_dir})")
        return rows
    from datasets import load_dataset
    print(f"Downloading {dataset_id} (about 1-2 GB the first time)...")
    ds = load_dataset(dataset_id, split=split)
    cols = ds.column_names
    print("POPE columns:", cols)
    c_img_id = _col(cols, "image_source", "image_id", "image_name")
    c_cat = _col(cols, "category", "type", "split")
    c_q, c_a = _col(cols, "question", "text"), _col(cols, "answer", "label")
    meta = ds.remove_columns([c for c in cols if c == "image"])
    by_img = {}
    for i, r in enumerate(meta):
        by_img.setdefault(r[c_img_id], {}).setdefault(r[c_cat], []).append(i)
    full = sorted(k for k, v in by_img.items() if len(v) >= 3)
    rng = random.Random(seed)
    if len(full) >= n_images:
        chosen = rng.sample(full, n_images)
    else:
        # fallback if the hub copy does not share images across settings:
        # take an equal number of images from each setting
        print(f"Only {len(full)} images appear in all settings; sampling per setting instead.")
        cats = sorted({c for v in by_img.values() for c in v})
        chosen = []
        for c in cats:
            pool = sorted(k for k, v in by_img.items() if c in v and k not in chosen)
            chosen += rng.sample(pool, min(len(pool), n_images // len(cats)))
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for img_id in chosen:
        path = os.path.join(img_dir, f"{img_id}.jpg")
        first = True
        for cat, idxs in sorted(by_img[img_id].items()):
            for i in idxs:
                r = ds[i]
                if first and not os.path.exists(path):
                    r["image"].convert("RGB").save(path, quality=92)
                first = False
                rows.append(dict(qid=f"pope|{cat}|{i}", image_id=img_id, image=path, setting=cat,
                                 question=r[c_q].strip(), gold=r[c_a].strip().lower()))
    with open(qpath, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} POPE questions for {len(chosen)} images -> {out_dir}")
    return rows


def load_textvqa_subset(out_dir, n=50, seed=417, dataset_id="lmms-lab/textvqa", split="validation"):
    """Small text-reading set (TextVQA, Singh et al. 2019). Streamed, so only n images download.
    Returns [] (with a message) if the dataset cannot be loaded."""
    qpath = os.path.join(out_dir, "textvqa_questions.jsonl")
    if os.path.exists(qpath):
        return [json.loads(l) for l in open(qpath, encoding="utf-8")]
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_id, split=split, streaming=True).shuffle(seed=seed, buffer_size=500)
    except Exception as e:
        print("TextVQA not available, skipping text reading on real photos:", e)
        return []
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for i, r in enumerate(ds):
        if len(rows) >= n:
            break
        answers = r.get("answers") or []
        if not answers or r.get("image") is None:
            continue
        path = os.path.join(img_dir, f"textvqa_{i}.jpg")
        r["image"].convert("RGB").save(path, quality=92)
        rows.append(dict(qid=f"textvqa|{i}", image=path, question=r["question"], answers=list(answers)))
    with open(qpath, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} TextVQA questions -> {out_dir}")
    return rows
