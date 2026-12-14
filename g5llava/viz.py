"""Figures for the report (saved as PNG at 200 dpi)."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def _setup_fonts():
    """Use the bundled FreeSerif for Urdu glyphs that DejaVu Sans lacks."""
    from matplotlib import font_manager, rcParams
    f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts", "FreeSerifBold.ttf")
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        name = font_manager.FontProperties(fname=f).get_name()
        rcParams["font.family"] = ["sans-serif"]
        rcParams["font.sans-serif"] = ["DejaVu Sans", name]


_setup_fonts()


def ur(text):
    """matplotlib draws letters left-to-right and unjoined; reshape + reorder Urdu if the
    helper packages are installed (pip install arabic-reshaper python-bidi)."""
    text = str(text)
    if not any("\u0600" <= ch <= "\u06ff" for ch in text):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


COND_LABEL = {"en": "English", "ur": "Urdu", "ur_ans_ur": "Urdu + 'answer in Urdu'"}
COND_COLOR = {"en": "#2a6fdb", "ur": "#e07b00", "ur_ans_ur": "#3a9e5f"}


def _save(fig, path):
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def bars_by_condition(table, value="accuracy", index="qtype", title="", path=None, ylim=(0, 1)):
    """Grouped bars: one group per task, one bar per condition."""
    p = table.pivot_table(index=index, columns="cond", values=value)
    conds = [c for c in COND_LABEL if c in p.columns]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(p)), 3.8))
    x = np.arange(len(p))
    w = 0.8 / len(conds)
    for i, c in enumerate(conds):
        b = ax.bar(x + (i - (len(conds) - 1) / 2) * w, p[c].values, w, label=COND_LABEL[c], color=COND_COLOR[c])
        for rect, v in zip(b, p[c].values):
            if not np.isnan(v):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=6, rotation=90 if len(conds) > 2 else 0, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(p.index, rotation=20, ha="right")
    ax.set_ylim(*ylim)
    ax.set_ylabel(value)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def pope_bars(table, group="setting", hue=None, path=None, title="POPE"):
    """Accuracy, F1 and yes-ratio per POPE setting (optionally split by `hue`)."""
    metrics = ["accuracy", "f1", "yes_ratio"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, m in zip(axes, metrics):
        if hue:
            p = table.pivot_table(index=group, columns=hue, values=m)
            p.plot.bar(ax=ax, rot=0, legend=(m == "accuracy"))
        else:
            table.set_index(group)[m].plot.bar(ax=ax, rot=0, color="#2a6fdb")
        ax.set_title(m)
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def confusion(cm, title="", path=None):
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * cm.shape[1], 1.0 + 0.6 * cm.shape[0]))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(cm.shape[1]))
    ax.set_xticklabels(cm.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(cm.shape[0]))
    ax.set_yticklabels(cm.index, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, int(v), ha="center", va="center", fontsize=8,
                        color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    return _save(fig, path)


def image_grid(images, captions, cols=4, path=None, size=3.0, title=None):
    images = list(images)
    if not images:
        print(f"(nothing to show for: {title or path})")
        return None
    cols = min(cols, len(images))
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows + 0.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, im, cap in zip(axes, images, captions):
        ax.imshow(im)
        ax.set_title("\n".join(ur(l) for l in str(cap).split("\n")), fontsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def attention_share_plot(shares_by_label, path=None):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for lab, s in shares_by_label.items():
        ax.plot(range(len(s)), s, marker=".", label=lab)
    ax.set_xlabel("language-model layer")
    ax.set_ylabel("attention on image tokens")
    ax.set_title("How much the answer tokens attend to the 576 image tokens")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def wrap(text, n=60, max_lines=5):
    """Wrap each line separately (keeps the line breaks you put in)."""
    import textwrap
    out = []
    for line in str(text).split("\n"):
        out += textwrap.wrap(line, n) or [""]
    return "\n".join(out[:max_lines])
