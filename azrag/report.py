"""Step 6: figures and README results section.

    python -m azrag.report --config configs/default.yaml
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import cli, read_jsonl  # noqa: E402

log = logging.getLogger(__name__)
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
COND_LABEL = {"closed_book": "Closed-book", "rag": "RAG", "oracle": "Oracle context"}
COLORS = {"closed_book": "#94a3b8", "rag": "#2563eb", "oracle": "#16a34a"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def md_table(df: pd.DataFrame, pct_cols=(), fmt="{:.3f}") -> str:
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = []
        for c, v in row.items():
            if isinstance(v, (float, np.floating)):
                cells.append(f"{100 * v:.1f}%" if c in pct_cols else fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def main_metric(gen: pd.DataFrame) -> str:
    return "Judge acc" if "Judge acc" in gen and gen["Judge acc"].notna().any() else "F1"


def figures(cfg) -> dict:
    out = cfg["_results"] / "figures"
    out.mkdir(exist_ok=True)
    made = {}
    rp = cfg["_results"] / "retrieval.csv"
    if rp.exists():
        r = pd.read_csv(rp, index_col=0)
        ks = [c for c in r.columns if c.startswith("Recall@")]
        fig, ax = plt.subplots(figsize=(8, 4))
        x, w = np.arange(len(r)), 0.8 / len(ks)
        for i, k in enumerate(ks):
            ax.bar(x + i * w - 0.4 + w / 2, r[k] * 100, w, label=k,
                   color=["#bfdbfe", "#60a5fa", "#1d4ed8", "#1e3a8a"][i % 4])
        ax.set_xticks(x, r.index, rotation=20, ha="right")
        ax.set_ylabel("% of questions")
        ax.set_ylim(0, 100)
        ax.set_title("Retrieval: is the source passage in the top-k?")
        ax.legend()
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        fig.savefig(out / "retrieval_recall.png")
        plt.close(fig)
        made["retrieval"] = "retrieval_recall.png"

    gp = cfg["_results"] / "generation.csv"
    if gp.exists():
        g = pd.read_csv(gp)
        m = main_metric(g)
        piv = g.pivot(index="model", columns="condition", values=m)
        piv = piv[[c for c in ["closed_book", "rag", "oracle"] if c in piv]]
        piv = piv.sort_values(piv.columns[-1])
        fig, ax = plt.subplots(figsize=(8, 0.6 * len(piv) + 1.5))
        y, h = np.arange(len(piv)), 0.8 / len(piv.columns)
        for i, c in enumerate(piv.columns):
            ax.barh(y + i * h - 0.4 + h / 2, piv[c] * 100, h, label=COND_LABEL[c], color=COLORS[c])
        ax.set_yticks(y, piv.index)
        ax.set_xlabel(f"{m} (%)")
        ax.set_xlim(0, 100)
        ax.set_title("Answer quality of small LLMs in Azerbaijani")
        ax.legend(loc="lower right")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(out / "generation_quality.png")
        plt.close(fig)
        made["generation"] = "generation_quality.png"

        rag = g[g["condition"] == "rag"]
        if len(rag) and rag["Tokens/s"].notna().any():
            fig, ax = plt.subplots(figsize=(6.5, 4))
            ax.scatter(rag["Tokens/s"], rag[m] * 100, s=60, color="#2563eb")
            for _, row in rag.iterrows():
                ax.annotate(row["model"], (row["Tokens/s"], row[m] * 100), fontsize=8,
                            xytext=(4, 4), textcoords="offset points")
            ax.set_xlabel("Generation speed (tokens / s, Colab T4)")
            ax.set_ylabel(f"RAG {m} (%)")
            ax.set_title("Quality vs speed")
            fig.tight_layout()
            fig.savefig(out / "quality_vs_speed.png")
            plt.close(fig)
            made["speed"] = "quality_vs_speed.png"
    return made


def findings(cfg) -> list[str]:
    f = []
    rp, gp = cfg["_results"] / "retrieval.csv", cfg["_results"] / "generation.csv"
    if rp.exists():
        r = pd.read_csv(rp, index_col=0)
        best = r.index[0]
        f.append(f"Best retriever: **{best}** (MRR@10 {r.loc[best, 'MRR@10']:.3f}, "
                 f"Recall@5 {100 * r.loc[best, 'Recall@5']:.1f}%).")
        if "bm25" in r.index and "bm25-stem" in r.index:
            d = r.loc["bm25-stem", "MRR@10"] - r.loc["bm25", "MRR@10"]
            f.append(f"Light prefix stemming changes BM25 MRR@10 by **{d:+.3f}** "
                     f"({r.loc['bm25', 'MRR@10']:.3f} → {r.loc['bm25-stem', 'MRR@10']:.3f}).")
    if gp.exists():
        g = pd.read_csv(gp)
        m = main_metric(g)
        piv = g.pivot(index="model", columns="condition", values=m)
        if "rag" in piv:
            b = piv["rag"].idxmax()
            f.append(f"Best model with RAG: **{b}** ({m} {100 * piv.loc[b, 'rag']:.1f}%).")
            if "closed_book" in piv:
                gain = (piv["rag"] - piv["closed_book"]).mean() * 100
                f.append(f"Retrieval adds on average **{gain:+.1f} points** of {m} over closed-book answering.")
            if "oracle" in piv:
                gap = (piv["oracle"] - piv["rag"]).mean() * 100
                f.append(f"Perfect retrieval (oracle) would add another **{gap:+.1f} points** on average: "
                         f"the cost of retrieval errors.")
    return f


def update_readme(cfg, made: dict, readme: Path = Path("README.md")):
    bench = read_jsonl(cfg["_data"] / "benchmark.jsonl") if (cfg["_data"] / "benchmark.jsonl").exists() else []
    n_chunks = sum(1 for _ in open(cfg["_data"] / "corpus.jsonl", encoding="utf-8")) \
        if (cfg["_data"] / "corpus.jsonl").exists() else 0
    fig = (cfg["_results"] / "figures")
    block = [START, "", f"*{len(bench)} human-verified questions · {n_chunks:,} Wikipedia passages · "
             f"generated by `azrag.report`*", ""]
    rp, gp = cfg["_results"] / "retrieval.csv", cfg["_results"] / "generation.csv"
    if rp.exists():
        r = pd.read_csv(rp, index_col=0)
        cols = [c for c in r.columns if c.startswith(("Recall@", "MRR", "AnswerRecall@5"))] + ["ms_per_query"]
        block += ["### Retrieval", "", md_table(r[cols], pct_cols=[c for c in cols if "Recall" in c]), ""]
        if "retrieval" in made:
            block += [f"<p align='center'><img src='{(fig / made['retrieval']).as_posix()}' width='70%'/></p>", ""]
    if gp.exists():
        g = pd.read_csv(gp)
        m = main_metric(g)
        piv = g.pivot(index="model", columns="condition", values=m)
        piv = piv[[c for c in ["closed_book", "rag", "oracle"] if c in piv]].rename(columns=COND_LABEL)
        piv = piv.sort_values(piv.columns[-1], ascending=False)
        block += [f"### Answer generation ({m})", "", md_table(piv, pct_cols=list(piv.columns)), ""]
        full = g.set_index("model")
        block += ["<details><summary>All generation metrics</summary>", "", md_table(full), "", "</details>", ""]
        imgs = [made[k] for k in ("generation", "speed") if k in made]
        if imgs:
            block += ["<p align='center'>"] + [f"  <img src='{(fig / i).as_posix()}' width='48%'/>" for i in imgs] \
                + ["</p>", ""]
    fs = findings(cfg)
    if fs:
        block += ["**Key findings (automatic)**", ""] + [f"- {x}" for x in fs] + [""]
    block.append(END)
    text = readme.read_text(encoding="utf-8")
    pre, rest = text.split(START, 1)
    readme.write_text(pre + "\n".join(block) + rest.split(END, 1)[1], encoding="utf-8")
    log.info("README.md updated")


def report(cfg):
    made = figures(cfg)
    update_readme(cfg, made, Path(cfg.get("readme", "README.md")))


if __name__ == "__main__":
    report(cli("Figures and README results"))
