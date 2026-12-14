# Bug diary

Every real problem we hit, newest at the bottom: date, symptom, cause, fix, and how we checked the fix.
This goes in the report appendix. Only real entries: do not invent bugs.

## Found while the code was being written (before the GPU runs)
These were found while building the pipeline with an AI assistant (see `AI_USE.md`) and checked with
`pytest` and `tools/dry_run.py`.

| # | symptom | cause | fix | check |
|---|---|---|---|---|
| 1 | Urdu sign text drawn with empty boxes for ہ and ے | DejaVu Sans (the font that ships with matplotlib) has no glyphs for U+06C1 and U+06D2 | bundled GNU FreeSerif Bold (`assets/fonts/`) for Urdu text | inspected the rendered signs by eye |
| 2 | finger-gun and thumbs-up/down hands had a sideways thumb | the thumb was drawn pointing up *before* the hand was rotated 90°, so it ended up horizontal | draw the thumb pointing sideways, so the rotation turns it up or down | contact sheet of all 48 gesture images |
| 3 | a cloud could be hidden behind the sun, but its label said "cloud present" | the sun was drawn after clouds at the same position | draw the sun first and keep its area free | contact sheet of all scenes |
| 4 | the yes/no parser read "ہاں، بورڈ پر دواخانہ لکھا ہے" as **no** | the negation "نہ" was matched as a substring inside "دواخانہ" | match Urdu yes/no words on word boundaries | `tests/test_parsing.py::test_yes_no_urdu` |
| 5 | "on the right side" counted as a *yes* answer | "right" was in the yes-word list | removed it | unit test |
| 6 | risk of silently loading the model in float32 | transformers ≥ 4.56 renamed `torch_dtype` to `dtype`; the wrong name is ignored, not rejected | pick the argument by transformers version | code review |
| 7 | `urdu_utterances.csv` would not load (wrong number of columns) | English translations contain commas and were not quoted | rewrote the file with Python's `csv` writer | `pd.read_csv` gives 60 × 7 |
| 8 | the failure gallery crashed with "Number of rows must be a positive integer, not 0" | no failures of that type → empty image list | `image_grid` returns early when there is nothing to show | `tools/dry_run.py` |

## Found while running the notebooks on Colab
<!-- Add yours here. Template:
| 9 | YYYY-MM-DD | symptom (copy the error message) | cause | fix | how you checked | who |
-->
| # | date | symptom | cause | fix | check | who |
|---|---|---|---|---|---|---|
