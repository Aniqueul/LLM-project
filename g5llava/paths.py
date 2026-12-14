"""Where things are saved.

On Colab, results go to Google Drive (MyDrive/G5_LLaVA/results) so they survive a
disconnect. sync_to_repo() copies the small outputs (tables, figures, review sheets,
answer logs) into the repo's results/ folder so you can commit them to GitHub.
"""
import glob
import os
import shutil


class Paths:
    def __init__(self, repo, results):
        self.repo = repo
        self.results = results
        self.cache = os.path.join(results, "cache")          # raw model answers (jsonl, resumable)
        self.tables = os.path.join(results, "tables")
        self.figures = os.path.join(results, "figures")
        self.review = os.path.join(results, "review")        # manual-check sheets
        self.pope_data = os.path.join(results, "pope_data")  # downloaded POPE / TextVQA subset
        for d in (self.cache, self.tables, self.figures, self.review, self.pope_data):
            os.makedirs(d, exist_ok=True)

    def table(self, df, name, index=False):
        """Save a table as CSV and Markdown (Markdown pastes straight into the report)."""
        df.to_csv(os.path.join(self.tables, name + ".csv"), index=index, encoding="utf-8-sig")
        try:
            md = df.to_markdown(index=index, floatfmt=".3f")
        except Exception:
            md = df.to_string(index=index)
        with open(os.path.join(self.tables, name + ".md"), "w", encoding="utf-8") as f:
            f.write(md + "\n")
        return df

    def fig(self, name):
        return os.path.join(self.figures, name + ".png")

    def sync_to_repo(self):
        """Copy tables/figures/review sheets/answer logs into <repo>/results for committing."""
        if os.path.abspath(self.results) == os.path.abspath(os.path.join(self.repo, "results")):
            print("Results already inside the repo.")
            return
        n = 0
        for sub in ("tables", "figures", "review", "cache"):
            for f in glob.glob(os.path.join(self.results, sub, "*")):
                if os.path.isfile(f) and os.path.getsize(f) < 20_000_000:
                    dst = os.path.join(self.repo, "results", sub)
                    os.makedirs(dst, exist_ok=True)
                    shutil.copy2(f, dst)
                    n += 1
        print(f"Copied {n} result files into {os.path.join(self.repo, 'results')}")
