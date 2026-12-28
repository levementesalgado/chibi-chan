#!/usr/bin/env python3
"""Tokeniza data/processed/corpus.txt para artifacts/data/tokens.bin (uint16)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "data" / "processed" / "corpus.txt"
TOK_JSON = REPO / "artifacts" / "tokenizer" / "tokenizer-16384.json"
OUT_DIR = REPO / "artifacts" / "data"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--tokenizer", type=Path, default=TOK_JSON)
    ap.add_argument("--max-lines", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    corpus = args.corpus
    out_dir = args.out_dir
    tok = Tokenizer.from_file(str(args.tokenizer))
    eos = tok.token_to_id("<eos>")
    bos = tok.token_to_id("<bos>")
    lines = corpus.read_text(encoding="utf-8").splitlines()
    if args.max_lines:
        lines = lines[: args.max_lines]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tokens.bin"
    n_tokens = 0
    with out_path.open("wb") as f:
        batch = []
        for i, line in enumerate(lines):
            batch.append(line)
            if len(batch) == 512 or i == len(lines) - 1:
                encs = tok.encode_batch(batch)
                arr = np.concatenate(
                    [np.asarray(e.ids, dtype=np.uint16) for e in encs] + [np.asarray([eos], dtype=np.uint16)]
                )
                f.write(arr.tobytes())
                n_tokens += int(arr.size)
                batch = []
                if (i + 1) % 20000 < 512:
                    print(f"{i + 1}/{len(lines)} linhas, {n_tokens} tokens", flush=True)
    meta = {
        "path": str(out_path.relative_to(REPO)) if out_path.is_relative_to(REPO) else str(out_path),
        "dtype": "uint16",
        "n_tokens": n_tokens,
        "vocab_size": tok.get_vocab_size(),
        "bos_id": bos,
        "eos_id": eos,
        "tokenizer": str(args.tokenizer.relative_to(REPO)) if args.tokenizer.is_relative_to(REPO) else str(args.tokenizer),
        "lines": len(lines),
    }
    (out_dir / "tokens_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
