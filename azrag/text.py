"""Azerbaijani-aware text normalisation, tokenisation and chunking.

Azerbaijani has a dotted/dotless i distinction (İ/i and I/ı). Python's default ``str.lower``
maps "I" to "i" and "İ" to "i̇" (i + combining dot), which silently breaks string matching.
``normalize`` fixes this before lower-casing, which matters for BM25 and for answer matching.
"""
from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE = re.compile(r"\s+")


def az_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = az_lower(s)
    s = _PUNCT.sub(" ", s)
    return _SPACE.sub(" ", s).strip()


def tokenize(s: str, stem_prefix: int | None = None) -> list[str]:
    """Whitespace tokens of the normalised text.

    ``stem_prefix`` truncates every token to its first n characters: a crude but effective
    "light stemmer" for an agglutinative language, where one root carries many suffixes
    (Bakı, Bakıda, Bakının, Bakıdan ...).
    """
    toks = normalize(s).split()
    if stem_prefix:
        toks = [t[:stem_prefix] for t in toks]
    return toks


def chunk_text(text: str, chunk_words: int = 180, overlap_words: int = 30) -> list[str]:
    """Split an article into overlapping chunks of roughly ``chunk_words`` words.

    Paragraphs are packed greedily; a paragraph longer than a chunk is split by words.
    """
    paras = [p.strip() for p in text.split("\n") if len(p.strip().split()) >= 5]
    words: list[str] = []
    for p in paras:
        words.extend(p.split())
        words.append("\n")
    chunks, start, step = [], 0, max(1, chunk_words - overlap_words)
    content = [w for w in words]
    while start < len(content):
        piece = content[start:start + chunk_words]
        txt = " ".join(piece).replace(" \n ", "\n").replace("\n ", "\n").strip()
        if len(txt.split()) >= 30:
            chunks.append(txt)
        if start + chunk_words >= len(content):
            break
        start += step
    return chunks
