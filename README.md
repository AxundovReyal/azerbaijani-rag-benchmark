<h1 align="center">🇦🇿 AzRAG-Bench</h1>
<p align="center">
  <b>Retrieval-augmented question answering in Azerbaijani with small language models:<br>
  a human-verified benchmark and a systematic comparison of retrievers and LLMs</b>
</p>
<p align="center">
  <a href="https://colab.research.google.com/github/AxundovReyal/azerbaijani-rag-benchmark/blob/main/notebooks/run_on_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg"/></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/🤗-Transformers-FFD21E"/>
  <img src="https://img.shields.io/badge/RAG-BM25%20%7C%20dense%20%7C%20hybrid-2563eb"/>
  <img src="https://img.shields.io/badge/code-MIT-green"/>
  <img src="https://img.shields.io/badge/data-CC%20BY--SA%204.0-lightgrey"/>
</p>

---

## Abstract

Retrieval-Augmented Generation (RAG) is the standard way to let language models answer questions
over a document collection. Almost all RAG research, however, is done in English. Azerbaijani, which is
spoken by more than 30 million people, has no public benchmark for it.

This project builds one and uses it to answer three questions:

1. **Retrieval.** Which retriever finds the right passage in Azerbaijani? Classic BM25, multilingual dense
   embeddings, or a hybrid of the two? Does simple stemming help in an agglutinative language?
2. **Generation.** How well do *small* open LLMs (0.5–3 B parameters, runnable on a free GPU) answer in
   Azerbaijani when they are given the right context?
3. **Where errors come from.** Comparing *closed-book*, *RAG* and *oracle-context* answering separates
   missing knowledge, retrieval errors and reading-comprehension errors.

The benchmark is built from Azerbaijani Wikipedia. Questions are drafted by an LLM and then
**reviewed and corrected by a human**. Every number in this README can be reproduced on a free Google
Colab GPU with the notebook above.

## Results

<!-- RESULTS:START -->
> Results appear here after running the notebook (`python -m azrag.report` fills this section).
<!-- RESULTS:END -->

## Benchmark construction

```
Azerbaijani Wikipedia ──► 3,000 random articles (≥1,500 chars) ──► ~180-word overlapping passages
        │
        ▼
Qwen2.5-7B-Instruct drafts one question + short answer per article
        │  automatic filters: valid JSON · answer appears verbatim in passage · answer not in question
        ▼
Human review in a spreadsheet: keep / reject / correct
        │
        ▼
data/benchmark.jsonl  (question, answer, source passage, title, human_edited flag)
```

Questions must be **self-contained** (they name their subject instead of saying "this city"), because in
a retrieval setting the reader has not seen the passage. Answers are short factual spans (names, dates,
numbers, places), which makes automatic evaluation reliable.

## Experimental setup

**Retrievers**

| Name | Type | Model |
|---|---|---|
| `bm25` | lexical | BM25 over Azerbaijani-normalised tokens |
| `bm25-stem` | lexical | BM25 with 5-character prefix stemming |
| `MiniLM-multilingual` | dense | paraphrase-multilingual-MiniLM-L12-v2 |
| `LaBSE` | dense | LaBSE |
| `e5-base`, `e5-large` | dense | multilingual-e5 (base / large) |
| `bge-m3` | dense | BGE-M3 |
| `hybrid` | fusion | Reciprocal Rank Fusion of `bm25-stem` and `bge-m3` |

**Generators:** Qwen2.5 (0.5B, 1.5B, 3B), Llama 3.2 (1B, 3B) and Gemma 2 (2B), all instruction-tuned,
greedy decoding, identical prompts in Azerbaijani.

**Settings:** *closed-book* (question only), *RAG* (top-3 passages from the hybrid retriever), and
*oracle* (the gold passage).

**Metrics**

* Retrieval: Recall@k (the source passage is in the top k), MRR@10, and AnswerRecall@k (the answer string
  appears in any of the top-k passages).
* Generation: Exact Match and token F1 (SQuAD-style), *Contains* (the gold answer appears in the
  prediction, which is fairer to verbose small models), **LLM-judge accuracy** (Qwen2.5-7B decides whether
  the prediction states the same fact), refusal rate ("Bilmirəm"), and speed in tokens/s.

**Azerbaijani-specific details.** Text normalisation handles the dotted and dotless *i* correctly
(`İ→i`, `I→ı`). Python's default `lower()` turns "BAKI" into "baki" and silently breaks matching. Because
Azerbaijani is agglutinative (*Bakı, Bakıda, Bakının, Bakıdan…*), a light prefix stemmer is tested for BM25.

## Discussion

*To be written once the results are in.*

## Limitations

* Questions are drafted by Qwen2.5-7B and the same model is the judge, which may favour the Qwen family.
  Human review and the string-based metrics reduce, but do not remove, this bias.
* Each question has one gold passage. The same fact can appear in other passages, which is why
  AnswerRecall@k is reported next to Recall@k.
* Wikipedia questions are mostly short factual look-ups. Multi-hop reasoning and long answers are out of scope.
* The language check for answers is a simple heuristic.

## Reproduce

**Google Colab (recommended).** Open the notebook with the badge at the top and run the cells in order. All
data and results are saved to your Google Drive.

**Locally (GPU recommended)**

```bash
pip install -r requirements.txt
python -m azrag.corpus          --config configs/default.yaml   # 1. corpus
python -m azrag.make_qa         --config configs/default.yaml   # 2. draft questions → data/qa_review.csv
#    3. review data/qa_review.csv by hand (keep = 1/0, optional fixes)
python -m azrag.import_review   --config configs/default.yaml   # 4. → data/benchmark.jsonl
python -m azrag.retrieval_bench --config configs/default.yaml   # 5. retrieval
python -m azrag.generation_bench --config configs/default.yaml  # 6. generation (+ judge)
python -m azrag.report          --config configs/default.yaml   # 7. figures + README
```

**Tests** run offline with fake models (`configs/smoke.yaml`): `pytest -q`

## Repository structure

```
├── azrag/
│   ├── text.py              # Azerbaijani normalisation, tokenisation, chunking
│   ├── corpus.py            # Wikipedia → passages
│   ├── make_qa.py           # LLM question drafting + review spreadsheet
│   ├── import_review.py     # reviewed spreadsheet → benchmark
│   ├── retrievers.py        # BM25, dense, hybrid (RRF)
│   ├── retrieval_bench.py   # retrieval metrics
│   ├── llm.py               # batched chat generation with Hugging Face models
│   ├── generation_bench.py  # closed-book / RAG / oracle + LLM judge
│   ├── metrics.py           # EM, F1, contains, refusal, language check
│   └── report.py            # figures + README results
├── configs/                 # default (Colab) and smoke-test configs
├── notebooks/run_on_colab.ipynb
├── data/benchmark.jsonl     # the human-verified benchmark
├── results/                 # metrics, predictions, figures
└── tests/
```

## Author

**Reyal Akhundov** · Data Analytics Specialist, Baku Metro · BSc Computer Science, Azerbaijan Technical University

## License

Code: MIT. Benchmark data is derived from Azerbaijani Wikipedia and is released under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
