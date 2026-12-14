"""Turn free-text model answers (English or Urdu) into scorable values."""
import re
import unicodedata

from .vocab import EXPRESSIONS, GESTURES, NUM_WORDS_EN, NUM_WORDS_UR

# ------------------------------------------------------------------ script / normalisation
_ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LATIN = re.compile(r"[A-Za-z]")
_DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭ]")


def urdu_ratio(text):
    """Share of letters that are Arabic-script (Urdu). 0 = all Latin, 1 = all Urdu."""
    a = len(_ARABIC.findall(text or ""))
    l = len(_LATIN.findall(text or ""))
    return a / (a + l) if (a + l) else 0.0


def answered_in_urdu(text, threshold=0.5):
    return urdu_ratio(text) >= threshold


def norm_ur(text):
    """Normalise Urdu spelling variants so string matching is fair."""
    t = unicodedata.normalize("NFC", text or "")
    t = _DIACRITICS.sub("", t)
    t = (t.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace("ه", "ہ")
          .replace("ۀ", "ہ").replace("ة", "ہ").replace("ـ", "").replace("‌", "").replace("‍", ""))
    return t


def norm_text(text):
    """Lower-case, normalise Urdu, collapse whitespace, drop punctuation."""
    t = norm_ur(text).lower()
    t = re.sub(r"[\"'`“”‘’.,!?;:()\[\]{}<>*_#،۔؟٫٬\-–—/\\|]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------------------------------------------ yes / no
_YES_EN = {"yes", "yeah", "yep", "correct", "true"}
_NO_EN = {"no", "not", "nope", "false", "isn't", "aren't", "doesn't", "don't", "cannot", "can't", "none", "nothing"}
_YES_UR = ["جی ہاں", "ہاں", "درست", "صحیح"]
_NO_UR = ["جی نہیں", "نہیں", "نہ", "غلط"]
_AFFIRM_EN = re.compile(r"\b(there (is|are)|i (can )?see|the image (shows|contains|features)|it is|it's|they are)\b")


def _ur_words(text):
    """Urdu text as ' w1 w2 ... ' so phrases can be matched on word boundaries."""
    t = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    t = re.sub(r"[،۔؟٫٬]", " ", t)
    return " " + re.sub(r"\s+", " ", t).strip() + " "


def parse_yes_no(text):
    """Return 'yes', 'no' or 'unknown' for a free-text answer in English or Urdu.

    1. Look at the first sentence only (models often add explanations).
    2. The earliest explicit marker wins: yes/no words in English, ہاں/نہیں etc. in Urdu
       (Urdu phrases are matched as whole words, so 'نہ' inside 'دواخانہ' is ignored).
    3. No marker: an affirmative statement ('There is a dog...', '...ایک کتا ہے') counts as yes
       unless it contains a negation."""
    if not text:
        return "unknown"
    t = norm_ur(text).strip().lower()
    first = re.split(r"[.!?\n۔؟]", t, maxsplit=1)[0].strip() or t
    cands = []
    for m in re.finditer(r"[a-z']+", first):
        w = m.group(0)
        if w in _YES_EN:
            cands.append((m.start(), "yes"))
        elif w in _NO_EN:
            cands.append((m.start(), "no"))
    uw = _ur_words(first)
    for phrase in _NO_UR:
        i = uw.find(" " + norm_ur(phrase) + " ")
        if i >= 0:
            cands.append((i, "no"))
    for phrase in _YES_UR:
        i = uw.find(" " + norm_ur(phrase) + " ")
        if i >= 0:
            cands.append((i + 0.5, "yes"))   # on a tie ('جی نہیں' vs 'جی') negation wins
    if cands:
        en = [c for c in cands if c[1] in ("yes", "no")]
        return min(en)[1]
    if _AFFIRM_EN.search(first):
        return "yes"
    if re.search(r"(ہے|ہیں)\s*$", _ur_words(first).strip()):
        return "yes"
    return "unknown"


def parse_yes_no_pope_official(text):
    """POPE's original rule (Li et al., 2023): 'no' if the first sentence contains
    'no'/'not', otherwise 'yes'. Kept only for comparability with published numbers."""
    first = re.split(r"[.!?]", text or "", maxsplit=1)[0]
    words = re.sub(r"[^A-Za-z ]", " ", first).split()
    if "No" in words or "not" in words or "no" in words:
        return "no"
    return "yes"


# ------------------------------------------------------------------ numbers
_UR_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def parse_number(text):
    """First number in the answer (digits, Urdu digits, English or Urdu number words)."""
    if not text:
        return None
    t = norm_ur(text).translate(_UR_DIGITS).lower()
    cands = []
    for m in re.finditer(r"\d+", t):
        cands.append((m.start(), int(m.group(0))))
    for w, v in NUM_WORDS_EN.items():
        if w in ("no", "none"):
            continue  # too ambiguous ("no, there are three")
        for m in re.finditer(r"\b" + re.escape(w) + r"\b", t):
            cands.append((m.start(), v))
    toks = re.findall(r"[؀-ۿ]+", t)
    pos = 0
    for tok in toks:
        i = t.find(tok, pos)
        pos = i + len(tok)
        if tok in NUM_WORDS_UR:
            cands.append((i, NUM_WORDS_UR[tok]))
    return min(cands)[1] if cands else None


# ------------------------------------------------------------------ labels
def _find_label(text, table, skip_negated=True):
    """Which label (key of `table`) does the answer mention first?
    Each entry has syn_en (word-boundary match) and syn_ur (substring match).
    Returns (label or None, all_labels_found)."""
    if not text:
        return None, []
    t = norm_ur(text).lower()
    hits = []
    for key, v in table.items():
        best = None
        for s in sorted(v["syn_en"], key=len, reverse=True):
            for m in re.finditer(r"(?<![a-z])" + re.escape(s.lower()) + r"(?![a-z])", t):
                if skip_negated and re.search(r"\b(not|isn't|no|doesn't|nor)\s+(a\s+|an\s+|look\s+|appear\s+)?$",
                                              t[max(0, m.start() - 20):m.start()]):
                    continue
                best = m.start() if best is None else min(best, m.start())
        for s in v["syn_ur"]:
            i = t.find(norm_ur(s))
            if i >= 0:
                best = i if best is None else min(best, i)
        if best is not None:
            hits.append((best, key))
    if not hits:
        return None, []
    hits.sort()
    # "thumbs up" contains no other label, but "pointing" can appear while describing
    # a victory sign etc.; the earliest specific mention is used.
    return hits[0][1], [k for _, k in hits]


def parse_gesture(text):
    return _find_label(text, GESTURES)


def parse_expression(text):
    return _find_label(text, EXPRESSIONS)


# ------------------------------------------------------------------ text reading
def text_match(pred, gold):
    """Sign-reading is correct if the normalised gold text appears in the answer."""
    p, g = norm_text(pred).replace(" ", ""), norm_text(gold).replace(" ", "")
    return bool(g) and g in p


def vqa_accuracy(pred, answers):
    """Standard VQA accuracy: min(#annotators who gave this answer / 3, 1)."""
    p = norm_text(pred)
    if not answers:
        return None
    matches = sum(1 for a in answers if norm_text(a) and (norm_text(a) == p or f" {norm_text(a)} " in f" {p} "))
    return min(matches / 3.0, 1.0)
