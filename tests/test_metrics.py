from g5llava.metrics import pope_scores, chair, mentioned_objects, agreement


def test_pope_scores():
    s = pope_scores(["yes", "yes", "no", "no"], ["yes", "no", "yes", "no"])
    assert s["accuracy"] == 0.5 and s["false_positives"] == 1 and s["yes_ratio"] == 0.5
    assert abs(s["precision"] - 0.5) < 1e-9 and abs(s["recall"] - 0.5) < 1e-9


def test_chair():
    m = mentioned_objects("A red car is parked near a house. There is no dog. A man walks by.")
    assert m == {"car", "house", "person"}
    s, per = chair(["A house and a tree under the sun.", "Two cats sit on a table."],
                   [["house", "tree", "sun"], ["table", "cup"]])
    assert per[0]["hallucinated"] == [] and per[1]["hallucinated"] == ["cat"]
    assert s["chair_s"] == 0.5
    assert mentioned_objects("تصویر میں ایک گھر اور دو درخت ہیں") == {"house", "tree"}


def test_agreement():
    a = agreement([1, 1, 0, 0], [1, 0, 0, 0])
    assert a["n"] == 4 and a["percent_agreement"] == 0.75
