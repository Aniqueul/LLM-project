"""Export the gesture / expression taxonomy used in this project for reuse in the FYP.

    python -m g5llava.synth.export_fyp --out fyp_bridge
"""
import argparse
import json
import os

from ..vocab import EXPRESSIONS, GESTURES


def export(out):
    os.makedirs(out, exist_ok=True)
    tax = {
        "note": ("Shared label set for CS-417 G5 (LLaVA evaluation) and the FYP 'Gesture and Expression "
                 "Selection for LLM-Driven VR Agents in Urdu'. vrchat_gesture_index follows VRChat's "
                 "GestureLeft/GestureRight convention (0 Neutral, 1 Fist, 2 HandOpen, 3 FingerPoint, "
                 "4 Victory, 5 RockNRoll, 6 HandGun, 7 ThumbsUp); check it against the current VRChat "
                 "documentation before relying on it. Urdu strings need a native-speaker check."),
        "gestures": [dict(label=k, en=v["en"], ur=v["ur"], vrchat_gesture_index=v["vrchat"],
                          meaning_en=v["meaning_en"], meaning_ur=v["meaning_ur"]) for k, v in GESTURES.items()],
        "expressions": [dict(label=k, en=v["en"], ur=v["ur"]) for k, v in EXPRESSIONS.items()],
    }
    p = os.path.join(out, "taxonomy.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(tax, f, ensure_ascii=False, indent=2)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fyp_bridge")
    print("wrote", export(ap.parse_args().out))
