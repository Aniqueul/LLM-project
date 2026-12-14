"""Execute the notebooks on a CPU with a FAKE model, to check that every cell's logic runs
(data loading, caching, scoring, tables, figures, review sheets) before spending GPU time.

    python tools/dry_run.py            # all notebooks
    python tools/dry_run.py 03 04      # some of them

The fake model gives random but well-formed answers, so the numbers it produces are meaningless.
Cells that need a real GPU model (attention maps, the Gradio demo) are reported as skipped.
"""
import json
import os
import random
import shutil
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")


def fake_ask_batch(model, processor, images, questions, max_new_tokens=32):
    out = []
    for q in questions:
        rng = random.Random(hash(q) % 1000)
        if "Is there" in q or "کیا اس تصویر" in q or "Is the hand" in q or "Does the" in q or "کیا یہ شخص" in q or "کیا تصویر" in q or "کیا اس شخص" in q:
            out.append(rng.choice(["Yes", "No", "جی ہاں", "نہیں"]))
        elif "How many" in q or "کتنے" in q or "کتنی" in q:
            out.append(rng.choice(["3", "two", "چار"]))
        elif "gesture" in q or "اشارہ" in q:
            out.append(rng.choice(["thumbs up", "open palm", "انگوٹھا اوپر", "victory sign", "fist"]))
        elif "expression" in q or "emotion" in q or "تاثر" in q or "جذبے" in q:
            out.append(rng.choice(["happy", "sad", "حیران", "angry"]))
        elif "written" in q or "لکھا" in q:
            out.append(rng.choice(["BAKERY", "چائے", "OPEN"]))
        elif "Describe" in q or "بیان" in q:
            out.append(rng.choice(["A house and a tree under the sun with a dog.", "تصویر میں ایک گھر اور درخت ہے"]))
        else:
            out.append("stop")
    return out


class FakeTok:
    pad_token_id = 0

    def __call__(self, text, **k):
        return {"input_ids": list(range(len(text.split())))}

    def decode(self, *a, **k):
        return ""


class FakeProcessor:
    tokenizer = FakeTok()


def patch():
    import g5llava.model as M
    import g5llava.runner as R
    M.load_llava = lambda *a, **k: (None, FakeProcessor())
    M.ask_batch = fake_ask_batch
    M.ask = lambda m, p, im, q, max_new_tokens=32: fake_ask_batch(m, p, [im], [q])[0]
    M.gpu_mem_gb = lambda: 0.0
    R.ask_batch = fake_ask_batch


def fake_pope_data(paths, ann):
    """Stand-in POPE / TextVQA subsets built from the synthetic scenes (no download)."""
    from g5llava import prompts as P
    rows = []
    for a in ann.values():
        if a["kind"] != "scene":
            continue
        for setting in ("random", "popular", "adversarial"):
            for o, g in [(next(iter(a["objects"])), "yes"), ("dog", "no")]:
                rows.append(dict(qid=f"pope|{setting}|{a['image_id']}|{o}", image_id=a["image_id"], image=a["path"],
                                 setting=setting, question=P.pope_yn("en", o), gold=g))
    with open(os.path.join(paths.pope_data, "pope_questions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tv = [dict(qid=f"textvqa|{i}", image=r["image"], question="What does the sign say?", answers=["bakery"] * 10)
          for i, r in enumerate(rows[:10])]
    with open(os.path.join(paths.pope_data, "textvqa_questions.jsonl"), "w", encoding="utf-8") as f:
        for r in tv:
            f.write(json.dumps(r) + "\n")


def run_notebook(path, ns):
    nb = json.load(open(path, encoding="utf-8"))
    ok = skipped = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        import re
        src = re.sub(r"^from IPython\.display import .*$", "", "".join(c["source"]), flags=re.M)
        if "setup" in c["metadata"].get("tags", []):
            continue
        try:
            exec(compile(src, f"{os.path.basename(path)}[cell {i}]", "exec"), ns)
            ok += 1
        except ModuleNotFoundError as e:
            skipped += 1
            print(f"   - cell {i}: skipped (needs {e.name}, available on Colab)")
        except Exception as e:
            needs_model = ("processor(" in src or "attention_map" in src or "torch" in src or "build_demo" in src
                           or "image_token_id" in src)
            if needs_model:
                skipped += 1
                print(f"   - cell {i}: skipped (needs the real GPU model): {type(e).__name__}")
                continue
            print(f"   ! cell {i} FAILED:\n" + "".join(traceback.format_exception(e)[-6:]))
            raise
    return ok, skipped


def main(which):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: plt.close("all")
    patch()
    from g5llava import experiments as E
    from g5llava.paths import Paths
    tmp = tempfile.mkdtemp(prefix="g5dry_")
    os.chdir(ROOT)
    paths = Paths(ROOT, tmp)
    ann, _ = E.load_synthetic(ROOT)
    fake_pope_data(paths, ann)
    ns = dict(REPO=ROOT, RESULTS=tmp, paths=paths, IN_COLAB=False, __name__="__dryrun__",
              display=lambda *a, **k: None, Markdown=str, os=os, sys=sys)
    nbs = sorted(f for f in os.listdir(os.path.join(ROOT, "notebooks")) if f[:2].isdigit())
    if which:
        nbs = [f for f in nbs if f[:2] in which]
    for f in nbs:
        print(f"== {f}")
        paths.sync_to_repo = lambda: print("   (sync skipped in dry run)")
        ok, sk = run_notebook(os.path.join(ROOT, "notebooks", f), ns)
        print(f"   {ok} cells ran, {sk} skipped")
    print("outputs in", tmp)
    for sub in ("tables", "figures", "review"):
        print(sub, sorted(os.listdir(os.path.join(tmp, sub))))
    return tmp


if __name__ == "__main__":
    main(sys.argv[1:])
