"""Step 4: retrieval benchmark.

    python -m azrag.retrieval_bench --config configs/default.yaml

For every question, each retriever ranks all corpus chunks. Metrics:
    Recall@k        the chunk the question was written from is in the top k
    MRR@10          mean reciprocal rank of that chunk (0 if not in the top 10)
    AnswerRecall@k  the answer string appears in at least one of the top-k chunks
                    (more lenient: the same fact can appear in several chunks)
Outputs: results/retrieval.csv and data/runs/<retriever>.jsonl (top chunks per question).
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from .config import cli, read_jsonl, write_jsonl
from .retrievers import build_retriever
from .text import normalize

log = logging.getLogger(__name__)


def evaluate_run(run: list[list[int]], gold_idx: list[int], answers: list[str], norm_texts: list[str],
                 ks: list[int]) -> dict:
    res = {}
    ranks = []
    for r, g in zip(run, gold_idx):
        ranks.append(r.index(g) + 1 if g in r else None)
    for k in ks:
        res[f"Recall@{k}"] = float(np.mean([rk is not None and rk <= k for rk in ranks]))
    res["MRR@10"] = float(np.mean([1 / rk if rk is not None and rk <= 10 else 0 for rk in ranks]))
    for k in ks:
        hits = [any(f" {normalize(a)} " in f" {norm_texts[d]} " for d in r[:k]) for r, a in zip(run, answers)]
        res[f"AnswerRecall@{k}"] = float(np.mean(hits))
    return res


def retrieval_bench(cfg: dict) -> pd.DataFrame:
    rc = cfg["retrieval"]
    ks = rc.get("k", [1, 5, 10])
    depth = max(max(ks), 10, cfg.get("generation", {}).get("top_k", 3))
    corpus = read_jsonl(cfg["_data"] / "corpus.jsonl")
    bench = read_jsonl(cfg["_data"] / "benchmark.jsonl")
    texts = [c["text"] for c in corpus]
    norm_texts = [normalize(t) for t in texts]
    pos = {c["chunk_id"]: i for i, c in enumerate(corpus)}
    gold = [pos[b["chunk_id"]] for b in bench]
    queries = [b["question"] for b in bench]
    answers = [b["answer"] for b in bench]
    log.info("Retrieval benchmark: %d questions, %d chunks", len(bench), len(corpus))

    built, rows = {}, []
    for spec in rc["retrievers"]:
        name = spec["name"]
        try:
            log.info("Retriever %s ...", name)
            t0 = time.time()
            r = build_retriever(spec, texts, cfg["_data"] / "emb", built)
            built[name] = r
            t1 = time.time()
            run = r.search(queries, depth)
            t2 = time.time()
            m = evaluate_run(run, gold, answers, norm_texts, ks)
            m.update({"retriever": name, "index_s": round(t1 - t0, 1),
                      "ms_per_query": round(1000 * (t2 - t1) / max(len(queries), 1), 1)})
            rows.append(m)
            write_jsonl([{"id": b["id"], "chunk_ids": [corpus[d]["chunk_id"] for d in run_q]}
                         for b, run_q in zip(bench, run)], cfg["_data"] / "runs" / f"{name}.jsonl")
            log.info("  %s", {k: round(v, 3) for k, v in m.items() if k.startswith(("Recall", "MRR"))})
        except Exception as e:
            log.warning("Skipping retriever %s: %s: %s", name, type(e).__name__, e)

    df = pd.DataFrame(rows).set_index("retriever").sort_values("MRR@10", ascending=False)
    df.to_csv(cfg["_results"] / "retrieval.csv")
    log.info("\n%s", df.round(3).to_string())
    return df


if __name__ == "__main__":
    retrieval_bench(cli("Retrieval benchmark"))
