"""Resumable evaluation runner.

Free Colab disconnects. Every answer is appended to a JSONL file (on Google Drive),
so re-running a cell skips everything already answered and continues where it stopped.
"""
import json
import os
import time

import pandas as pd
from PIL import Image

from .model import ask_batch


def load_cache(path):
    rows = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                        rows[r["key"]] = r
                    except json.JSONDecodeError:
                        pass   # a half-written last line after a disconnect
    return rows


def _open(img, transform=None):
    im = img if isinstance(img, Image.Image) else Image.open(img)
    im = im.convert("RGB")
    return transform(im) if transform else im


def run(items, model, processor, cache_path, batch_size=8, transform=None, desc="LLaVA"):
    """items: list of dicts with keys
         key            unique id (question id + condition)
         image          path or PIL image
         question       prompt text sent to the model
         max_new_tokens
       plus any metadata you want copied into the result.
    Returns a DataFrame with one row per item and an 'answer' column."""
    try:
        from tqdm.auto import tqdm
    except ImportError:            # progress bar is optional
        class tqdm:                # noqa: N801
            def __init__(self, total=0, desc=""):
                self.n, self.total = 0, total
            def update(self, k):
                self.n += k
            def close(self):
                pass
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    done = load_cache(cache_path)
    todo = [it for it in items if it["key"] not in done]
    print(f"[{desc}] {len(items)} items, {len(items) - len(todo)} cached, {len(todo)} to run -> {cache_path}")
    groups = {}
    for it in todo:
        groups.setdefault(it.get("max_new_tokens", 32), []).append(it)
    bar = tqdm(total=len(todo), desc=desc)
    with open(cache_path, "a", encoding="utf-8") as f:
        for mnt, group in groups.items():
            bs = batch_size if mnt <= 64 else max(1, batch_size // 2)
            i = 0
            while i < len(group):
                chunk = group[i:i + bs]
                try:
                    t0 = time.time()
                    answers = ask_batch(model, processor, [_open(c["image"], transform) for c in chunk],
                                        [c["question"] for c in chunk], max_new_tokens=mnt)
                    dt = (time.time() - t0) / len(chunk)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and bs > 1:
                        import torch
                        torch.cuda.empty_cache()
                        bs = max(1, bs // 2)
                        print(f"OOM -> batch size {bs}")
                        continue
                    raise
                for c, a in zip(chunk, answers):
                    r = {k: v for k, v in c.items() if k != "image"}
                    r["image"] = c["image"] if isinstance(c["image"], str) else None
                    r.update(answer=a, seconds=round(dt, 3))
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    done[r["key"]] = r
                f.flush()
                bar.update(len(chunk))
                i += len(chunk)
    bar.close()
    return pd.DataFrame([done[it["key"]] for it in items])
