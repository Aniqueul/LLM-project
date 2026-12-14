import json, os
from collections import Counter

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic")


def test_dataset_consistency():
    ann = json.load(open(os.path.join(ROOT, "annotations.json"), encoding="utf-8"))
    qs = [json.loads(l) for l in open(os.path.join(ROOT, "questions.jsonl"), encoding="utf-8")]
    ids = {a["image_id"] for a in ann}
    assert len(ann) == 140
    for a in ann:
        assert os.path.exists(os.path.join(ROOT, a["file"]))
    assert all(q["image_id"] in ids for q in qs)
    # every question exists in both languages
    c = Counter(q["qid"].rsplit("|", 1)[0] for q in qs)
    assert set(c.values()) == {2}
    by_id = {a["image_id"]: a for a in ann}
    for q in qs:
        if q["qtype"] == "pope_yn":
            present = q["probe"] in by_id[q["image_id"]]["objects"]
            assert (q["gold"] == "yes") == present
        if q["qtype"] == "count":
            assert by_id[q["image_id"]]["objects"][q["probe"]] == q["gold"]
