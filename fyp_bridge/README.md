# FYP bridge

Material this course project shares with our FYP, *Gesture and Expression Selection for LLM-Driven VR Agents in Urdu*.

| file | what it is | use in the FYP |
|---|---|---|
| `taxonomy.json` | 8 hand gestures (VRChat GestureLeft/Right set + thumbs-down) and 6 expressions, with English/Urdu names, meanings and VRChat gesture indices | one label set for the dataset, the classifier and the avatar |
| `urdu_utterances.csv` | 60 Urdu sentences, each labelled with the gesture (or `none`) and the expression an agent should show, plus an English translation | seed / test data for text → gesture selection (frontier LLM vs fine-tuned XLM-RoBERTa) |
| `../data/synthetic/` | 140 images with exact gesture / expression labels | test whether a vision-language model can *perceive* the gesture an avatar shows (the reverse direction: image → label) |

Notes
* Everything here is **synthetic** and was written for this project. Native speakers must check the Urdu
  (`checked_by_native_speaker` column) before it is used for training.
* 60 sentences are a seed, not a training set. Grow it with your FYP data-collection protocol, and keep a separate
  held-out test split.
* Verify the VRChat gesture indices against the current VRChat avatar-parameter documentation. Driving gestures over
  OSC normally uses your own avatar parameters, not the built-in GestureLeft/GestureRight ones.
* Regenerate `taxonomy.json` after changing `g5llava/vocab.py`: `python -m g5llava.synth.export_fyp --out fyp_bridge`.
