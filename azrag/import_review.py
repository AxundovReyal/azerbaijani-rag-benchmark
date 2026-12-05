"""Step 3: turn the human-reviewed CSV into the final benchmark.

    python -m azrag.import_review --config configs/default.yaml

Reads data/qa_review.csv (edited by a human) and writes data/benchmark.jsonl.
Rows with keep = 1 / y / yes / bəli / + are kept; *_fixed columns override the generated text.
"""
from __future__ import annotations

import csv
import logging

from .config import cli, read_jsonl, write_jsonl
from .text import normalize

log = logging.getLogger(__name__)
YES = {"1", "y", "yes", "b", "bəli", "beli", "+", "true", "x", "ok"}


def import_review(cfg: dict) -> list[dict]:
    cand = {r["id"]: r for r in read_jsonl(cfg["_data"] / "qa_candidates.jsonl")}
    path = cfg["_data"] / "qa_review.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")  # Excel in some locales saves with ';'
        rows = list(csv.DictReader(f, dialect=dialect))

    out, edited, warn = [], 0, 0
    for r in rows:
        if str(r.get("keep", "")).strip().lower() not in YES:
            continue
        c = cand.get(r["id"])
        if c is None:
            log.warning("Unknown id %s, skipped", r["id"])
            continue
        q = (r.get("question_fixed") or "").strip() or r["question"].strip()
        a = (r.get("answer_fixed") or "").strip() or r["answer"].strip()
        edited += int(q != c["question"] or a != c["answer"])
        if normalize(a) not in normalize(c["text"]):
            warn += 1
            log.warning("%s: answer '%s' does not appear verbatim in the source text (kept anyway)", r["id"], a)
        out.append({"id": r["id"], "question": q, "answer": a, "chunk_id": c["chunk_id"], "doc_id": c["doc_id"],
                    "title": c["title"], "context": c["text"], "human_edited": q != c["question"] or a != c["answer"]})

    write_jsonl(out, cfg["_data"] / "benchmark.jsonl")
    log.info("Reviewed %d candidates: kept %d (%d edited by hand), rejected %d. %d answers not verbatim.",
             len(rows), len(out), edited, len(rows) - len(out), warn)
    return out


if __name__ == "__main__":
    import_review(cli("Import the human-reviewed QA file"))
