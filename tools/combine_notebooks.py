"""Combine several notebooks into one that runs top to bottom.

    python tools/combine_notebooks.py a.ipynb b.ipynb c.ipynb -o combined.ipynb

Cells tagged 'setup' are kept only once; cells tagged 'standalone-only' are dropped and a
single 'copy results into the repo' cell is added at the end.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbtools import code, combine  # noqa: E402

SYNC = code('''
#@title Copy tables, figures and review sheets into the repo (so you can commit them)
paths.sync_to_repo()
''', tags=["standalone-only"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", default="G5 LLaVA - Complete project")
    a = ap.parse_args()
    print("wrote", combine(a.notebooks, a.out, a.title, final_cells=[SYNC]))
