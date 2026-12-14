# GitHub guide for two members

The course document says the repo needs *"README, requirements.txt and github commits from all … members
(This will be verified for each member individually)"*. So the history has to show what each of us actually did.

**Rules we follow:**
* Each member commits **only from their own GitHub account**, on their own computer (or their own Colab), with
  their own name and email. Never commit for the other person, and never change the author or date of a commit.
* Commit **small and often**: one logical change per commit, with a clear message. Every commit is real work:
  adding code you have read and understood, a fix, a result, a review, or a report section. No empty or cosmetic
  "padding" commits. The teacher can see the diff of every commit.
* The project used an AI assistant; `docs/AI_USE.md` says so. Committing code doesn't mean claiming you wrote
  every line by hand. It means you added it, you understand it, and you can explain it in the viva.

---------------------------------------------------------------------------------------------------
## 1. One-time setup (each member)
1. Create a GitHub account if you don't have one, and install Git (Windows: https://git-scm.com/download/win).
   VS Code's *Source Control* panel works too.
2. Tell Git who you are. Use the **same email as your GitHub account**, or the commits won't be linked to you:
   ```
   git config --global user.name  "Muhammad Talha Rauf"
   git config --global user.email "your-github-email@example.com"
   ```
3. Log in once: `gh auth login`, using the GitHub CLI from https://cli.github.com.
   The alternative is the browser login that Git for Windows shows on your first push.

## 2. Create the repository (one member, e.g. Talha)
1. On github.com: **New repository** → name `llava-g5-cs417` → **Public** (Colab can then clone it without a
   password) → *don't* add a README → Create.
2. **Settings → Collaborators → Add people** → Anique's username. Anique accepts the e-mail invitation.

## 3. First commit: an empty skeleton (Talha)
Start from an **empty folder**, not from the whole zip. Then the history shows the project being put together
step by step, and each member adds the parts they own.
```
mkdir llava-g5-cs417 && cd llava-g5-cs417
git init -b main
# copy from the zip: README.md, LICENSE, .gitignore, requirements.txt
git add README.md LICENSE .gitignore requirements.txt
git commit -m "chore: project skeleton (README, license, requirements)"
git remote add origin https://github.com/<talha-username>/llava-g5-cs417.git
git push -u origin main
```

## 4. The other member clones it (Anique)
```
git clone https://github.com/<talha-username>/llava-g5-cs417.git
cd llava-g5-cs417
```

## 5. Daily workflow: branch → commits → pull request → merge
```
git pull                                   # always start from the latest main
git checkout -b feat/synthetic-dataset     # one branch per piece of work
# ... add or edit files ...
git add g5llava/synth/draw.py
git commit -m "feat(synth): procedural hand-gesture drawing (VRChat gesture set)"
git add g5llava/synth/generate.py
git commit -m "feat(synth): scenes, exact annotations and EN/UR questions"
git push -u origin feat/synthetic-dataset
```
On GitHub: **Compare & pull request**. The **other member reviews it** (reads the diff, leaves a comment, approves),
then **Merge**. Pull requests and reviews are visible evidence that both of you worked on the project.

Commit message style: `feat:` new feature · `fix:` bug fix · `test:` tests · `docs:` documentation ·
`exp:` experiment results · `refactor:` restructure without changing behaviour · `chore:` setup.

---------------------------------------------------------------------------------------------------
## 6. Who adds what: a suggested split
Split it so that each person **owns** parts they can explain in the viva, roughly half each.
Adjust it to what you actually do, and keep `docs/CONTRIBUTIONS.md` truthful.

### Talha: model, reproduction, ablations, debugging
| branch | files | example commits |
|---|---|---|
| `feat/core` | `g5llava/__init__.py`, `model.py`, `prompts.py`, `vocab.py` | "feat: 4-bit LLaVA-1.5 loader and chat prompt" · "feat: EN/UR prompt templates" |
| `feat/parsing-metrics` | `parsing.py`, `metrics.py`, `tests/test_parsing.py`, `tests/test_metrics.py` | "feat: bilingual yes/no and number parser" · "test: parser edge cases incl. Urdu negation" · "feat: POPE metrics and CHAIR" |
| `feat/runner-pope` | `runner.py`, `pope.py`, `paths.py` | "feat: resumable runner with Drive cache" · "feat: POPE subset loader" |
| `feat/ablations-debug` | `notebooks/01_…`, `04_…`, `05_…`, `attention.py`, `viz.py` | "feat: attention heat map over 576 image tokens" · "exp: POPE notebook" · "exp: ablations notebook" |
| `exp/results-pope` | `results/tables/01_*`, `04_*`, `results/figures/…` | "exp: POPE results on 50 COCO photos" · "exp: ablation results A1–A4" |

### Anique: dataset, English-vs-Urdu evaluation, demo, FYP bridge
| branch | files | example commits |
|---|---|---|
| `feat/synthetic-dataset` | `g5llava/synth/*`, `assets/fonts/*`, `data/synthetic/*`, `tests/test_dataset.py` | "feat(synth): hand gestures" · "feat(synth): faces and avatar cards" · "feat(synth): scenes with POPE-style negatives" · "data: generated 140-image G5 set" |
| `feat/fyp-bridge` | `fyp_bridge/*`, `g5llava/synth/export_fyp.py` | "feat: shared gesture/expression taxonomy" · "data: 60 labelled Urdu sentences" |
| `feat/en-ur-eval` | `g5llava/experiments.py`, `notebooks/02_…`, `03_…` | "feat: EN vs UR conditions and scoring" · "feat: manual review sheet + kappa" |
| `feat/demo` | `app/gradio_app.py`, `notebooks/06_…` | "feat: Gradio demo with EN/UR toggle and heat map" |
| `exp/results-en-ur` | `results/tables/03_*`, `results/figures/03_*` | "exp: EN vs UR results on synthetic set" |

### Both (each from their own account)
* **Urdu proof-reading:** whoever checks a file commits the fixes: "fix(ur): more natural Urdu for count question".
* **Manual review:** each person commits **their own column** of the review sheets after filling it:
  "review: Talha's labels for 03 open answers". Commit the agreed final columns together, in one commit by either of you.
* **Bug diary:** each person adds the bugs **they** hit while running: "docs: bug diary – OOM at batch 8 on T4".
* **Report:** split the sections (`docs/REPORT_TEMPLATE.md`). Each person commits their own sections.
* **Executed notebooks:** whoever ran a notebook commits its executed copy.
* `tools/`, `docs/HOW_TO_RUN.md`, this guide: whoever sets them up.

Sharing a single Colab run is fine. The person who ran it commits the results.
When the other person re-runs something, for example after an Urdu fix, they commit their own results.

---------------------------------------------------------------------------------------------------
## 7. Committing results from Colab directly (optional)
Committing from your PC (Step 6 of HOW_TO_RUN) is easier. To push from Colab instead, create a token
(GitHub → Settings → Developer settings → Fine-grained tokens, with access to only this repo and
*Contents: read and write*), then:
```
from getpass import getpass
token = getpass("GitHub token: ")
!git -C /content/llava-g5-cs417 config user.name  "Your Name"
!git -C /content/llava-g5-cs417 config user.email "your-github-email@example.com"
!git -C /content/llava-g5-cs417 add results
!git -C /content/llava-g5-cs417 commit -m "exp: POPE results (Colab T4)"
!git -C /content/llava-g5-cs417 push https://{token}@github.com/<owner>/llava-g5-cs417.git HEAD:main
```
Never paste the token into a cell that you save, or into a commit.

## 8. Before submission: checklist
- [ ] README results table filled; Colab badge points to your repo
- [ ] `notebooks/G5_LLaVA_Complete.ipynb` runs top to bottom on Colab; executed copy committed
- [ ] `requirements.txt` present
- [ ] `results/` has tables, figures and both filled review sheets
- [ ] `docs/bug_diary.md` has your own entries from the runs
- [ ] `docs/CONTRIBUTIONS.md` and `docs/AI_USE.md` are truthful and up to date
- [ ] both members have several meaningful commits and at least one reviewed pull request each
- [ ] the report PDF is in `report/` (optional, if the teacher wants it in the repo)
