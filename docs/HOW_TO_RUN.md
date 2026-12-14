# How to run everything: step by step

Total GPU time is about 2.5–3 hours on a free Colab T4, plus about 1–2 hours for each member's manual check.
Do the GitHub steps first (`docs/GITHUB_GUIDE.md`, steps 1–4), so Colab can clone the repo.

---------------------------------------------------------------------------------------------------
## Step 0: Before you start (both members, 15 min)
1. Unzip `llava-g5-cs417.zip` on your PC.
2. **Check the Urdu.** One native speaker should read every Urdu string in:
   * `g5llava/prompts.py` (the questions),
   * `g5llava/vocab.py` (`ur` and `syn_ur` fields, `SIGN_WORDS_UR`, `COCO_UR`),
   * `fyp_bridge/urdu_utterances.csv` (set `checked_by_native_speaker` to `yes` after checking).

   Fix anything unnatural. If you change a question, re-run `python -m g5llava.synth.generate --out data/synthetic`
   so `questions.jsonl` is rebuilt. Commit the corrections yourself; this is real, visible work.
3. Optional, on a PC: `pip install -r requirements.txt`, then `python -m pytest -q tests` and `python tools/dry_run.py`.
   Both should finish without errors. This checks the code logic with a fake model.

---------------------------------------------------------------------------------------------------
## Step 1: Open the notebook in Colab
* **Repo is on GitHub and public:** go to `https://colab.research.google.com/github/<your-username>/llava-g5-cs417/blob/main/notebooks/G5_LLaVA_Complete.ipynb`
  (or click the badge in the README).
* **Repo is private, or not pushed yet:** upload `llava-g5-cs417.zip` to Google Drive in a folder named
  `G5_LLaVA` (path `MyDrive/G5_LLaVA/llava-g5-cs417.zip`). Then in Colab use **File > Upload notebook** and pick
  `notebooks/G5_LLaVA_Complete.ipynb` (or one of `01`–`06`). The setup cell unzips the code from Drive.

## Step 2: Choose the GPU
**Runtime > Change runtime type > Hardware accelerator: T4 GPU > Save.**

## Step 3: Run the setup cell
1. In the first code cell, replace `YOUR-GITHUB-USERNAME` in `REPO_URL` with your username. Leave it as it is if you use the zip.
2. Run the cell. Allow Google Drive access when asked.
3. It should print `GPU: Tesla T4`. If it prints `NONE`, do step 2 again.

## Step 4: Run the notebooks
You can either run everything at once, or one notebook per session.

**Option A: everything at once.** In `G5_LLaVA_Complete.ipynb`, choose **Runtime > Run all**. Keep the tab open.
Free Colab can disconnect after 1–3 hours. If it does, reconnect and **Run all** again: every model answer is saved
in `MyDrive/G5_LLaVA/results/cache/*.jsonl`, so nothing already answered is recomputed.

**Option B: one notebook per session** (more reliable on free Colab). Run them in this order:

| order | notebook | what to check when it finishes |
|---|---|---|
| 1 | `02_Synthetic_Dataset` | the example grids look right (no GPU needed; works on the CPU runtime too) |
| 2 | `01_Reproduction_POPE` | the POPE table has 3 settings + `all`; there is a false-positive gallery |
| 3 | `03_Gesture_Expression_EN_vs_UR` | the accuracy bar chart has 3 colours (EN, UR, UR + answer in Urdu) |
| 4 | `04_Ablations` | `04_ablation_summary` has the rows A1–A4 |
| 5 | `05_Debugging_and_Internals` | "image tokens: 576"; the attention heat maps appear |
| 6 | `06_Gradio_Demo` | a `https://….gradio.live` link appears; open it |

If you see **CUDA out of memory**, set `BATCH_SIZE = 4` in the Settings cell and run again.

## Step 5: Manual check (each member, independently)
1. In Google Drive, open `MyDrive/G5_LLaVA/results/review/`. There are two files:
   * `03_open_answers_review.csv`: gestures, expressions and scene descriptions in EN / UR / UR + answer in Urdu
     (180 rows with the default `REVIEW_PER_TYPE = 20`)
   * `01_real_photos_open_review.csv`: descriptions and counts on the 50 COCO photos (about 100 rows)
2. Open each file in Google Sheets (double-click, then **Open with Google Sheets**). Look at the image named in
   `image_id`: the synthetic images are in `data/synthetic/images/`, the COCO photos in `results/pope_data/images/`.
3. **Talha fills only the `talha_*` columns and Anique fills only the `anique_*` columns. Don't look at each other's
   columns until both are done.** This independence is what makes the agreement score (Cohen's kappa) meaningful.
   * `*_correct`: 1 = correct, 0.5 = partly correct, 0 = wrong. For Urdu answers, judge the meaning, not the spelling.
   * `*_unsupported_claims`: the number of statements that are not true of the image (an invented object,
     a wrong colour, a wrong count, made-up text).
4. Then sit together. Fill `final_correct` and `final_unsupported_claims` for each row, and write any reasons in `notes`.
5. **File > Download > CSV**, keeping the **same file name**, and upload it back to the same Drive folder (replace).
6. Re-run the last two cells of notebook 03 (and of 01). They print the agreement and the final tables.
7. Commit the filled sheets: each member commits from their own account (see the GitHub guide).

## Step 6: Get the results into GitHub
1. At the end of each notebook, the cell **"Copy tables, figures and review sheets into the repo"** copies them
   into `/content/llava-g5-cs417/results/` in Colab. To commit them from your PC instead (simpler), download the
   folder `MyDrive/G5_LLaVA/results` from Drive (right-click > Download), unzip it, and copy `tables/`, `figures/`,
   `review/` and `cache/` into `results/` of your local repo.
   Don't copy `pope_data/`: those are downloaded COCO images, about 10 MB, and they don't belong in the repo.
2. **Executed notebooks (with outputs) for the teacher:** in Colab use **File > Download > Download .ipynb**, save as
   `notebooks/executed/G5_LLaVA_Complete_executed.ipynb` (or `01_…_executed.ipynb` etc.) and commit it.
   Or use **File > Save a copy in GitHub**, which commits directly from Colab.
3. Fill the results table in `README.md` from `results/tables/*.md`.

## Step 7: Combine notebooks (if you edited the separate ones)
* If you edited the cell text in `tools/build_notebooks.py`, run `python tools/build_notebooks.py`.
  It rewrites `01`–`06` and `G5_LLaVA_Complete.ipynb` together.
* If you edited the `.ipynb` files themselves (in Colab or VS Code), combine them with:
  `python tools/combine_notebooks.py notebooks/01_Reproduction_POPE.ipynb notebooks/02_Synthetic_Dataset.ipynb notebooks/03_Gesture_Expression_EN_vs_UR.ipynb notebooks/04_Ablations.ipynb notebooks/05_Debugging_and_Internals.ipynb notebooks/06_Gradio_Demo.ipynb -o notebooks/G5_LLaVA_Complete.ipynb`

  The setup cell is kept once, and the per-notebook "copy results" cells become one cell at the end.

## Step 8: The live demo (week 16–17)
1. 10 minutes before your slot, open `06_Gradio_Demo` in Colab, choose the T4, and run all. Open the `gradio.live` link.
2. Demo script (5 min): see `docs/PRESENTATION_OUTLINE.md`.
3. Backup if Colab or the Wi-Fi fails: screenshots or a 1-minute screen recording of the demo, made the day before.

---------------------------------------------------------------------------------------------------
## Running on your own PC instead (RTX 3070, 8 GB)
LLaVA-1.5-7B in 4-bit uses about 4.5 GB, so it fits. In a fresh Python 3.10–3.12 environment:
```
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
jupyter lab   # open notebooks/…, skip nothing: the setup cell detects it is not on Colab
```
Results then go to `results/` inside the repo. bitsandbytes supports Windows from version 0.43 on.
If it fails on Windows, use WSL2 or Colab. The course requires the notebook to run on Colab, so do the
final run there anyway.

## Troubleshooting
| problem | fix |
|---|---|
| `SystemExit: Set REPO_URL…` | put your repo URL in the setup cell, or upload the zip to `MyDrive/G5_LLaVA/` |
| `CUDA out of memory` | `BATCH_SIZE = 4` (or 2); Runtime > Restart session; run again |
| `No GPU` / very slow | Runtime > Change runtime type > T4 GPU |
| "You cannot currently connect to a GPU due to usage limits" | free-tier quota used up; wait some hours, or run the remaining notebooks on another member's Google account (Drive results are per account, so share the `G5_LLaVA` folder) |
| `Found N image tokens, expected 576` | old transformers; re-run the setup cell (it upgrades to ≥ 4.48) |
| POPE download fails | run the cell again (the Hugging Face hub is sometimes slow); the subset is saved on Drive after the first success |
| Urdu shows as disconnected letters in figures | the setup cell installs `arabic-reshaper` and `python-bidi`; re-run it |
| answers in the review CSV look garbled in Excel | open it in Google Sheets, or in Excel use Data > From Text/CSV > UTF-8 |
