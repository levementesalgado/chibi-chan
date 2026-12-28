#!/usr/bin/env python3
"""Baixa shards seletivos do corpus Carolina (C4AI/USP, CC-BY-4.0) e registra proveniência.

Uso:
    python train/scripts/fetch_carolina.py            # baixa amostra padrão
    python train/scripts/fetch_carolina.py --all-soc  # baixa todos os shards de social_media
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw" / "carolina"
MANIFEST = REPO / "data" / "raw" / "carolina_manifest.jsonl"
BASE = "https://huggingface.co/datasets/carolina-c4ai/corpus-carolina/resolve/main/"

# Amostra inicial: cobre textos gerais, redes sociais, wiki e domínio público.
SAMPLE_SHARDS = [
    "corpus/public_domain_works/PUBa.xml.gz",
    "corpus/social_media/SOCa.xml.gz",
    "corpus/social_media/SOCb.xml.gz",
    "corpus/university_domains/UNIa.xml.gz",
    "corpus/university_domains/UNIb.xml.gz",
    "corpus/university_domains/UNIg.xml.gz",
    "corpus/wikis/pt-BR/WIKa.xml.gz",
    "corpus/wikis/pt/WIKaa.xml.gz",
    "corpus/wikis/pt/WIKab.xml.gz",
    "corpus/wikis/pt/WIKac.xml.gz",
    "corpus/datasets_and_other_corpora/pt-BR/DATa.xml.gz",
    "corpus/datasets_and_other_corpora/pt-BR/DATb.xml.gz",
    "corpus/datasets_and_other_corpora/pt-BR/DATc.xml.gz",
]
TAXONOMY_OF = {
    "public_domain_works": "PUB",
    "social_media": "SOC",
    "university_domains": "UNI",
    "wikis": "WIK",
    "datasets_and_other_corpora": "DAT",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def taxonomy_of(shard: str) -> str:
    parts = shard.split("/")
    folder = parts[1] if len(parts) > 1 else ""
    return TAXONOMY_OF.get(folder, folder)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-soc", action="store_true", help="inclui SOCc..SOCz")
    args = ap.parse_args()
    shards = list(SAMPLE_SHARDS)
    if args.all_soc:
        shards += [f"corpus/social_media/SOC{c}.xml.gz" for c in "cdefghijklmnopqrstuvwxyz"]
    RAW.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for shard in shards:
        dest = RAW / shard
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size == 0:
            url = BASE + shard
            print(f"baixando {shard} ...", flush=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.rename(dest)
        record = {
            "path": shard,
            "file": str(dest.relative_to(REPO)),
            "taxonomy": taxonomy_of(shard),
            "bytes": dest.stat().st_size,
            "sha256": sha256(dest),
            "source": BASE + shard,
            "license": "CC-BY-4.0 (Carolina; licenças das obras originais devem ser observadas)",
        }
        manifest.append(record)
        print(f"ok {shard} ({record['bytes']} bytes)", flush=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8") as f:
        for record in manifest:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"manifesto: {MANIFEST} ({len(manifest)} shards)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
