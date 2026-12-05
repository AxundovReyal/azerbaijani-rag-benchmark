"""Step 1: build the retrieval corpus from Azerbaijani Wikipedia.

    python -m azrag.corpus --config configs/default.yaml

Output: data/corpus.jsonl with one chunk per line: {chunk_id, doc_id, title, text}
"""
from __future__ import annotations

import logging
import random

from .config import cli, read_jsonl, write_jsonl
from .text import chunk_text

log = logging.getLogger(__name__)


def load_articles(c: dict, seed: int) -> list[dict]:
    if c.get("source") == "local":  # used by tests and for custom document collections
        return read_jsonl(c["path"])
    from datasets import load_dataset

    ds = load_dataset(c.get("dataset", "wikimedia/wikipedia"), c.get("subset", "20231101.az"), split="train")
    log.info("Loaded %d Wikipedia articles", len(ds))
    ds = ds.filter(lambda x: len(x["text"]) >= c.get("min_chars", 1500))
    log.info("%d articles have at least %d characters", len(ds), c.get("min_chars", 1500))
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    ds = ds.select(sorted(idx[:c.get("n_articles", 3000)]))
    return [{"doc_id": str(r["id"]), "title": r["title"], "text": r["text"]} for r in ds]


def build_corpus(cfg: dict) -> list[dict]:
    c = cfg["corpus"]
    arts = load_articles(c, cfg.get("seed", 0))
    rows = []
    for a in arts:
        for j, ch in enumerate(chunk_text(a["text"], c.get("chunk_words", 180), c.get("overlap_words", 30))):
            rows.append({"chunk_id": f"{a['doc_id']}_{j}", "doc_id": a["doc_id"], "title": a["title"],
                         "text": f"{a['title']}\n{ch}"})
    write_jsonl(rows, cfg["_data"] / "corpus.jsonl")
    log.info("Corpus: %d articles -> %d chunks -> %s", len(arts), len(rows), cfg["_data"] / "corpus.jsonl")
    return rows


if __name__ == "__main__":
    build_corpus(cli("Build the Azerbaijani Wikipedia corpus"))
