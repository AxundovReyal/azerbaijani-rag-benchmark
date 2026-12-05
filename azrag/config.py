from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    root = Path(cfg.get("paths", {}).get("root", "."))
    cfg["_data"] = root / cfg.get("paths", {}).get("data", "data")
    cfg["_results"] = root / cfg.get("paths", {}).get("results", "results")
    cfg["_data"].mkdir(parents=True, exist_ok=True)
    cfg["_results"].mkdir(parents=True, exist_ok=True)
    return cfg


def cli(description: str) -> dict:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return load_config(args.config)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
