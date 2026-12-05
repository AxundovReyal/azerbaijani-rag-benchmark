"""Offline tests: text processing, metrics, retrieval, review import and the full pipeline
with fake models (configs/smoke.yaml)."""
import csv
import shutil
from pathlib import Path

import pandas as pd
import pytest

from azrag.config import load_config, read_jsonl
from azrag.metrics import contains, exact_match, is_refusal, looks_azerbaijani, token_f1
from azrag.text import chunk_text, normalize, tokenize

ROOT = Path(__file__).resolve().parents[1]


def test_azerbaijani_lowercase():
    assert normalize("İÇƏRİŞƏHƏR") == "içərişəhər"
    assert normalize("BAKI") == "bakı"  # dotless ı, not "baki"
    assert normalize("Bakı, 1967-ci il!") == "bakı 1967 ci il"


def test_stemming():
    assert tokenize("Bakıda Bakının", stem_prefix=4) == ["bakı", "bakı"]


def test_chunking_overlap():
    text = " ".join(f"w{i}" for i in range(500))
    ch = chunk_text(text, chunk_words=100, overlap_words=20)
    assert len(ch) == 6 and ch[1].split()[0] == "w80"


def test_metrics():
    assert exact_match("BAKI", "Bakı") == 1.0
    assert token_f1("Bakı şəhəri", "Bakı") == pytest.approx(2 / 3)
    assert contains("Cavab: 1967-ci ildə", "1967") == 1.0
    assert contains("19678", "1967") == 0.0
    assert is_refusal("Bilmirəm.") and not is_refusal("Bakı")
    assert looks_azerbaijani("Gəncə şəhərində") and looks_azerbaijani("1967")


@pytest.fixture(scope="module")
def smoke_cfg():
    import subprocess
    import sys
    subprocess.run([sys.executable, str(ROOT / "tests/fixtures/make_fixture.py")], check=True)
    tmp = ROOT / "tests/_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy(ROOT / "README.md", tmp / "README.md")
    import os
    os.chdir(ROOT)
    return load_config(ROOT / "configs/smoke.yaml")


def test_full_pipeline(smoke_cfg):
    from azrag.corpus import build_corpus
    from azrag.generation_bench import generation_bench
    from azrag.import_review import import_review
    from azrag.make_qa import make_qa
    from azrag.report import report
    from azrag.retrieval_bench import retrieval_bench

    cfg = smoke_cfg
    corpus = build_corpus(cfg)
    assert len(corpus) >= 6 and all(c["text"].startswith(c["title"]) for c in corpus)

    cands = make_qa(cfg)
    assert len(cands) >= 5
    # simulate a human review in Excel (semicolon-separated): keep all but one, fix one answer
    path = cfg["_data"] / "qa_review.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    rows[0]["keep"] = "0"
    for r in rows[1:]:
        r["keep"] = "bəli"
    rows[1]["question_fixed"] = "Düzəldilmiş sual?"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    bench = import_review(cfg)
    assert len(bench) == len(rows) - 1
    assert bench[0]["question"] == "Düzəldilmiş sual?" and bench[0]["human_edited"]

    r = retrieval_bench(cfg)
    assert {"bm25", "bm25-stem", "dense", "hybrid"} <= set(r.index)
    assert (r["Recall@10"] >= r["Recall@1"]).all()

    g = generation_bench(cfg)
    piv = g.pivot(index="model", columns="condition", values="Contains")
    assert (piv["oracle"] >= piv["closed_book"]).all()  # fake model can only answer with context
    assert (cfg["_results"] / "generation_per_question.csv").exists()

    # resuming: a second run must reuse saved predictions
    g2 = generation_bench(cfg)
    pd.testing.assert_frame_equal(g.reset_index(drop=True), g2.reset_index(drop=True))

    report(cfg)
    text = (ROOT / "tests/_tmp/README.md").read_text(encoding="utf-8")
    assert "### Retrieval" in text and "Answer generation" in text and "\\" not in text.split("RESULTS:START")[1]
    assert (cfg["_results"] / "figures" / "retrieval_recall.png").exists()


def test_parse_json():
    from azrag.make_qa import parse_json
    assert parse_json('Budur: {"question": "Paytaxt?", "answer": "Bakı"} hazır') == {"question": "Paytaxt?",
                                                                                    "answer": "Bakı"}
    assert parse_json("cavab yoxdur") is None
