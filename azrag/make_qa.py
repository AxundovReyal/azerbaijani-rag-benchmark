"""Step 2: generate candidate question-answer pairs with an LLM and export them for human review.

    python -m azrag.make_qa --config configs/default.yaml

Output:
    data/qa_candidates.jsonl  all generated pairs
    data/qa_review.csv        the file to review in Excel / Google Sheets (see README)
"""
from __future__ import annotations

import csv
import json
import logging
import random
import re

from .config import cli, read_jsonl, write_jsonl
from .llm import ChatLLM
from .text import normalize

log = logging.getLogger(__name__)

PROMPT = """Aşağıdakı MƏTN Azərbaycan Vikipediyasındandır. Bu mətnə əsasən bir sual və onun qısa cavabını hazırla.

Qaydalar:
1. Sual Azərbaycan dilində olsun və mətni görməyən adam üçün də aydın olsun: mövzunun adını sualda açıq yaz, "bu", "o", "həmin" kimi sözlər işlətmə.
2. Cavab mətndə olduğu kimi keçən qısa ifadə olsun (1-6 söz): ad, tarix, rəqəm, yer və s.
3. Cavabı sualın içində yazma.
4. Yalnız JSON qaytar, başqa heç nə yazma: {{"question": "...", "answer": "..."}}

MƏTN:
{text}"""

REVIEW_COLS = ["id", "keep", "question", "answer", "question_fixed", "answer_fixed", "answer_in_text",
               "title", "text", "notes"]


def parse_json(s: str) -> dict | None:
    m = re.search(r"\{.*?\}", s, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d.get("question"), str) and isinstance(d.get("answer"), str) else None
    except json.JSONDecodeError:
        return None


def select_chunks(corpus: list[dict], n: int, seed: int, min_words: int = 80) -> list[dict]:
    """At most one chunk per article, long enough to contain a fact."""
    by_doc: dict[str, list[dict]] = {}
    for c in corpus:
        if len(c["text"].split()) >= min_words:
            by_doc.setdefault(c["doc_id"], []).append(c)
    rng = random.Random(seed)
    docs = sorted(by_doc)
    rng.shuffle(docs)
    return [rng.choice(by_doc[d]) for d in docs[:n]]


def make_qa(cfg: dict) -> list[dict]:
    q = cfg["qa"]
    corpus = read_jsonl(cfg["_data"] / "corpus.jsonl")
    n = q.get("n_candidates", 400)
    min_words = min(80, int(0.6 * cfg["corpus"].get("chunk_words", 180)))
    chunks = select_chunks(corpus, int(n * 1.3), cfg.get("seed", 0), min_words)  # some generations fail the checks
    llm = ChatLLM(q["generator"], q.get("load_in_4bit", True), q.get("max_new_tokens", 200), q.get("batch_size", 8))
    outs = llm.generate([PROMPT.format(text=c["text"]) for c in chunks])

    rows, n_bad_json, n_bad_answer = [], 0, 0
    for c, o in zip(chunks, outs):
        d = parse_json(o)
        if d is None:
            n_bad_json += 1
            continue
        in_text = normalize(d["answer"]) in normalize(c["text"]) and len(normalize(d["answer"])) > 0
        leaked = normalize(d["answer"]) in normalize(d["question"])
        if not in_text or leaked:
            n_bad_answer += 1
            continue
        rows.append({"id": f"q{len(rows):04d}", "question": d["question"].strip(), "answer": d["answer"].strip(),
                     "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"], "text": c["text"],
                     "answer_in_text": in_text})
        if len(rows) >= n:
            break
    log.info("Generated %d valid pairs (%d invalid JSON, %d answer not in text or leaked into question)",
             len(rows), n_bad_json, n_bad_answer)
    write_jsonl(rows, cfg["_data"] / "qa_candidates.jsonl")

    with open(cfg["_data"] / "qa_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({"id": r["id"], "keep": "", "question": r["question"], "answer": r["answer"],
                        "question_fixed": "", "answer_fixed": "", "answer_in_text": int(r["answer_in_text"]),
                        "title": r["title"], "text": r["text"], "notes": ""})
    log.info("Review file written to %s", cfg["_data"] / "qa_review.csv")
    llm.unload()
    return rows


if __name__ == "__main__":
    make_qa(cli("Generate candidate QA pairs for human review"))
