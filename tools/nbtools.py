"""Tiny helpers to write .ipynb files without extra dependencies, and to combine notebooks."""
import json
import os


def md(src, tags=()):
    return {"cell_type": "markdown", "metadata": {"tags": list(tags)}, "source": src.strip("\n")}


def code(src, tags=()):
    return {"cell_type": "code", "metadata": {"tags": list(tags)}, "execution_count": None,
            "outputs": [], "source": src.strip("\n")}


def notebook(cells, title):
    for c in cells:
        lines = c["source"].split("\n")
        c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": title, "provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def write(nb, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:03d}"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)


def combine(paths, out_path, title, final_cells=()):
    """Concatenate notebooks into one that runs top to bottom.
    Cells tagged 'setup' are kept only the first time; cells tagged 'standalone-only'
    are dropped (e.g. the 'copy results to repo' cell that every notebook repeats)."""
    cells, seen_setup = [], False
    for i, p in enumerate(paths):
        nb = json.load(open(p, encoding="utf-8"))
        for c in nb["cells"]:
            tags = c.get("metadata", {}).get("tags", [])
            if "setup" in tags:
                if seen_setup:
                    continue
                seen_setup = True
            if "standalone-only" in tags:
                continue
            c = dict(c)
            c["outputs"] = [] if c["cell_type"] == "code" else c.get("outputs")
            if c["cell_type"] != "code":
                c.pop("outputs", None)
                c.pop("execution_count", None)
            cells.append(c)
    for c in final_cells:
        c = dict(c)
        if isinstance(c["source"], str):
            lines = c["source"].split("\n")
            c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cells.append(c)
    nb = json.load(open(paths[0], encoding="utf-8"))
    nb["cells"] = cells
    nb["metadata"]["colab"]["name"] = title
    write(nb, out_path)
    return out_path
