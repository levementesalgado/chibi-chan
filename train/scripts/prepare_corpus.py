#!/usr/bin/env python3
"""Extrai texto dos shards XML (TEI) da Carolina em um corpus de linhas limpas.

Saída:
    data/processed/corpus.txt      um parágrafo por linha (texto normalizado)
    data/processed/corpus_stats.json
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw" / "carolina"
OUT_DIR = REPO / "data" / "processed"
OUT = OUT_DIR / "corpus.txt"
STATS = OUT_DIR / "corpus_stats.json"
TEI = "{http://www.tei-c.org/ns/1.0}"
MIN_CHARS = 160

WS_RE = re.compile(r"\s+")


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def norm(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def extract_shard(path: Path, taxonomy: str, seen: set[str], out) -> Counter:
    stats: Counter = Counter()
    in_body = False
    with gzip.open(path, "rb") as f:
        for event, elem in ET.iterparse(f, events=("start", "end")):
            tag = local(elem.tag)
            if event == "start":
                if tag == "body":
                    in_body = True
                continue
            if tag == "body":
                in_body = False
            elif tag == "p" and in_body:
                text = norm("".join(elem.itertext()))
                if len(text) >= MIN_CHARS:
                    h = hash(text)
                    if h not in seen:
                        seen.add(h)
                        out.write(text + "\n")
                        stats["paragraphs"] += 1
                        stats["chars"] += len(text)
                        stats[f"tax_{taxonomy}"] += 1
                stats["seen"] += 1
            if in_body:
                elem.clear()
    return stats


def main() -> int:
    if not RAW.exists():
        print(f"nada em {RAW}; rode fetch_carolina.py antes", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = REPO / "data" / "raw" / "carolina_manifest.jsonl"
    tax_by_path = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            tax_by_path[rec["path"]] = rec["taxonomy"]
    total: Counter = Counter()
    seen: set[str] = set()
    with OUT.open("w", encoding="utf-8") as out:
        for path in sorted(RAW.rglob("*.xml.gz")):
            rel = str(path.relative_to(RAW))
            taxonomy = tax_by_path.get("corpus/" + rel.replace("corpus/", ""), rel.split("/")[0])
            s = extract_shard(path, taxonomy, seen, out)
            total.update(s)
            print(f"{rel}: {s['paragraphs']} parágrafos, {s['chars']} chars", flush=True)
    stats = {
        **{k: v for k, v in total.items()},
        "output": str(OUT.relative_to(REPO)),
        "min_chars": MIN_CHARS,
        "approx_tokens_4chars": total["chars"] // 4,
    }
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
