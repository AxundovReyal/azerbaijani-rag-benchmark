"""Step 5: answer-generation benchmark of small LLMs in three settings.

    python -m azrag.generation_bench --config configs/default.yaml

Settings
    closed_book  question only: what does the model already know (in Azerbaijani)?
    rag          question + top-k chunks from the chosen retriever: the realistic RAG system
    oracle       question + the gold chunk: reading ability with perfect retrieval
The gaps between them separate "knowledge", "retrieval" and "reading" errors.

Predictions are saved per model, so an interrupted Colab session can resume where it stopped.
An optional LLM judge scores semantic correctness, which string metrics miss.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import cli, read_jsonl, write_jsonl
from .llm import ChatLLM
from .metrics import contains, exact_match, is_refusal, looks_azerbaijani, token_f1

log = logging.getLogger(__name__)

RAG_PROMPT = """Aşağıdakı KONTEKST-ə əsaslanaraq SUAL-a Azərbaycan dilində qısa cavab ver (bir neçə söz, tam cümlə lazım deyil).
Cavab kontekstdə yoxdursa, yalnız "Bilmirəm" yaz.

KONTEKST:
{context}

SUAL: {question}
CAVAB:"""

CLOSED_PROMPT = """SUAL-a Azərbaycan dilində qısa cavab ver (bir neçə söz, tam cümlə lazım deyil).
Cavabı bilmirsənsə, yalnız "Bilmirəm" yaz.

SUAL: {question}
CAVAB:"""

JUDGE_PROMPT = """Sən imtahan cavablarını yoxlayırsan.
QİYMƏTLƏNDİRMƏ QAYDASI: MODEL CAVABI DÜZGÜN CAVAB ilə eyni faktı bildirirsə (sözlər fərqli olsa da), 1 yaz. Səhvdirsə, natamamdırsa və ya "Bilmirəm"dirsə, 0 yaz. Yalnız bir rəqəm yaz: 1 və ya 0.

SUAL: {question}
DÜZGÜN CAVAB: {gold}
MODEL CAVABI: {pred}
QİYMƏT:"""


def slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def build_prompts(bench, chunks_by_id, run, condition, top_k):
    prompts = []
    for b in bench:
        if condition == "closed_book":
            prompts.append(CLOSED_PROMPT.format(question=b["question"]))
            continue
        ids = [b["chunk_id"]] if condition == "oracle" else run[b["id"]][:top_k]
        ctx = "\n\n".join(f"[{i + 1}] {chunks_by_id[c]['text']}" for i, c in enumerate(ids))
        prompts.append(RAG_PROMPT.format(context=ctx, question=b["question"]))
    return prompts


def generation_bench(cfg: dict) -> pd.DataFrame:
    g = cfg["generation"]
    bench = read_jsonl(cfg["_data"] / "benchmark.jsonl")
    if g.get("max_questions"):
        bench = bench[:g["max_questions"]]
    chunks_by_id = {c["chunk_id"]: c for c in read_jsonl(cfg["_data"] / "corpus.jsonl")}
    run = {r["id"]: r["chunk_ids"] for r in read_jsonl(cfg["_data"] / "runs" / f"{g['retriever']}.jsonl")}
    conditions = g.get("conditions", ["closed_book", "rag", "oracle"])
    pred_dir = cfg["_results"] / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    for model_id in g["models"]:
        path = pred_dir / f"{slug(model_id)}.jsonl"
        if path.exists() and len(read_jsonl(path)) == len(bench) * len(conditions):
            log.info("Predictions for %s already exist, skipping (delete the file to rerun)", model_id)
            continue
        try:
            llm = ChatLLM(model_id, g.get("load_in_4bit", False), g.get("max_new_tokens", 48), g.get("batch_size", 8))
        except Exception as e:
            log.warning("Skipping %s: %s: %s", model_id, type(e).__name__, str(e)[:300])
            continue
        rows = []
        for cond in conditions:
            log.info("%s | %s", model_id, cond)
            t0_tok, t0_s = llm.tokens_generated, llm.seconds
            preds = llm.generate(build_prompts(bench, chunks_by_id, run, cond, g.get("top_k", 3)))
            tps = (llm.tokens_generated - t0_tok) / max(llm.seconds - t0_s, 1e-9)
            for b, p in zip(bench, preds):
                rows.append({"id": b["id"], "model": model_id, "condition": cond, "question": b["question"],
                             "gold": b["answer"], "pred": p.split("\n")[0].strip(), "tokens_per_s": round(tps, 1)})
        write_jsonl(rows, path)
        llm.unload()

    preds = [r for p in sorted(pred_dir.glob("*.jsonl")) for r in read_jsonl(p)]
    if not preds:
        raise RuntimeError("No predictions were produced. Check the model ids and your HF token.")
    df = pd.DataFrame(preds)

    jc = g.get("judge", {})
    if jc.get("enabled", False):
        judged_path = cfg["_results"] / "judge.jsonl"
        cache = {(r["model"], r["condition"], r["id"]): r["judge"] for r in read_jsonl(judged_path)} \
            if judged_path.exists() else {}
        todo = df[[(m, c, i) not in cache for m, c, i in zip(df["model"], df["condition"], df["id"])]]
        if len(todo):
            log.info("LLM judge (%s) on %d answers ...", jc["model"], len(todo))
            judge = ChatLLM(jc["model"], jc.get("load_in_4bit", True), 4, jc.get("batch_size", 8))
            outs = judge.generate([JUDGE_PROMPT.format(question=q, gold=gd, pred=p or "-")
                                   for q, gd, p in zip(todo["question"], todo["gold"], todo["pred"])])
            for (m, c, i), o in zip(zip(todo["model"], todo["condition"], todo["id"]), outs):
                cache[(m, c, i)] = 1.0 if o.strip()[:1] == "1" else 0.0
            judge.unload()
            write_jsonl([{"model": m, "condition": c, "id": i, "judge": v} for (m, c, i), v in cache.items()],
                        judged_path)
        df["judge"] = [cache.get((m, c, i), np.nan) for m, c, i in zip(df["model"], df["condition"], df["id"])]

    df["EM"] = [exact_match(p, gd) for p, gd in zip(df["pred"], df["gold"])]
    df["F1"] = [token_f1(p, gd) for p, gd in zip(df["pred"], df["gold"])]
    df["Contains"] = [contains(p, gd) for p, gd in zip(df["pred"], df["gold"])]
    df["Refusal"] = [float(is_refusal(p)) for p in df["pred"]]
    df["Azerbaijani"] = [float(looks_azerbaijani(p)) for p in df["pred"]]
    df.to_csv(cfg["_results"] / "generation_per_question.csv", index=False, encoding="utf-8")

    cols = ["EM", "F1", "Contains"] + (["judge"] if "judge" in df else []) + ["Refusal", "Azerbaijani", "tokens_per_s"]
    summary = df.groupby(["model", "condition"])[cols].mean().reset_index()
    summary["model"] = summary["model"].str.split("/").str[-1]
    summary = summary.rename(columns={"judge": "Judge acc", "tokens_per_s": "Tokens/s", "Refusal": "Refusal rate",
                                      "Azerbaijani": "Answer in Azerbaijani"})
    summary.to_csv(cfg["_results"] / "generation.csv", index=False)
    log.info("\n%s", summary.round(3).to_string(index=False))
    return summary


if __name__ == "__main__":
    generation_bench(cli("Generation benchmark of small LLMs"))
