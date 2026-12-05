"""Retrievers: BM25 (plain and light-stemmed), dense sentence embeddings, and hybrid (RRF)."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

from .text import tokenize

log = logging.getLogger(__name__)


class BM25Retriever:
    def __init__(self, texts: list[str], stem_prefix: int | None = None):
        from rank_bm25 import BM25Okapi

        self.stem = stem_prefix
        self.bm25 = BM25Okapi([tokenize(t, stem_prefix) for t in texts])

    def scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query, self.stem))

    def search(self, queries: list[str], k: int) -> list[list[int]]:
        return [list(np.argsort(-self.scores(q))[:k]) for q in queries]


class DenseRetriever:
    def __init__(self, texts: list[str], model_id: str, cache_dir: Path, query_prefix: str = "",
                 passage_prefix: str = "", batch_size: int = 64, max_seq_length: int = 512):
        self.model_id, self.qp = model_id, query_prefix
        self.dummy = model_id.startswith("dummy:")
        if not self.dummy:
            import torch
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_id, device="cuda" if torch.cuda.is_available() else "cpu",
                                             trust_remote_code=True)
            self.model.max_seq_length = min(self.model.max_seq_length or max_seq_length, max_seq_length)
        key = hashlib.md5(("|".join(texts[:50]) + str(len(texts)) + model_id + passage_prefix).encode()).hexdigest()[:10]
        cache = Path(cache_dir) / f"emb_{model_id.replace('/', '_').replace(':', '_')}_{key}.npy"
        if cache.exists():
            self.emb = np.load(cache)
            log.info("  loaded cached embeddings %s", cache.name)
        else:
            self.emb = self._encode([passage_prefix + t for t in texts], batch_size)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.emb)

    def _encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.dummy:  # hashed bag of words, enough to test the plumbing
            v = np.zeros((len(texts), 256), dtype=np.float32)
            for i, t in enumerate(texts):
                for tok in tokenize(t, 5):
                    v[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1
            return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=True).astype(np.float32)

    def scores_matrix(self, queries: list[str]) -> np.ndarray:
        return self._encode([self.qp + q for q in queries]) @ self.emb.T

    def search(self, queries: list[str], k: int) -> list[list[int]]:
        s = self.scores_matrix(queries)
        return [list(np.argsort(-row)[:k]) for row in s]


class HybridRetriever:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (60 + rank_r(d))."""

    def __init__(self, retrievers: list, depth: int = 100, k_rrf: int = 60):
        self.rs, self.depth, self.k_rrf = retrievers, depth, k_rrf

    def search(self, queries: list[str], k: int) -> list[list[int]]:
        runs = [r.search(queries, self.depth) for r in self.rs]
        out = []
        for qi in range(len(queries)):
            fused: dict[int, float] = {}
            for run in runs:
                for rank, d in enumerate(run[qi]):
                    fused[int(d)] = fused.get(int(d), 0.0) + 1.0 / (self.k_rrf + rank + 1)
            out.append([d for d, _ in sorted(fused.items(), key=lambda x: -x[1])[:k]])
        return out


def build_retriever(spec: dict, texts: list[str], cache_dir: Path, built: dict):
    kind = spec.get("type", "dense")
    if kind == "bm25":
        return BM25Retriever(texts, spec.get("stem_prefix"))
    if kind == "hybrid":
        return HybridRetriever([built[n] for n in spec["combine"]])
    return DenseRetriever(texts, spec["model"], cache_dir, spec.get("query_prefix", ""),
                          spec.get("passage_prefix", ""), spec.get("batch_size", 64))
