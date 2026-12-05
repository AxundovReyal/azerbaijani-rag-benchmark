"""Answer-quality metrics (SQuAD-style, with Azerbaijani-aware normalisation)."""
from __future__ import annotations

from collections import Counter

from .text import normalize

REFUSALS = ("bilmirəm", "bilmirem", "kontekstdə yoxdur", "məlumat yoxdur")


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def contains(pred: str, gold: str) -> float:
    """1 if the gold answer appears inside the prediction. Fair to verbose small models."""
    g = normalize(gold)
    return float(bool(g) and f" {g} " in f" {normalize(pred)} ")


def is_refusal(pred: str) -> bool:
    n = normalize(pred)
    return any(normalize(r) in n for r in REFUSALS) and len(n.split()) <= 8


AZ_LETTERS = set("əğıöüşç")
TR_ONLY_HINTS = ("değil", "ğı ", "için", "olarak")


def looks_azerbaijani(pred: str) -> bool:
    """Heuristic language check: answer contains Azerbaijani-specific letters (ə is unique to
    Azerbaijani among Turkic Latin alphabets) or is short and Latin-only (names, numbers)."""
    low = pred.lower()
    if "ə" in low:
        return True
    if any(h in low for h in TR_ONLY_HINTS):
        return False
    return len(low.split()) <= 4 and not any(ord(ch) > 0x24F for ch in low)
