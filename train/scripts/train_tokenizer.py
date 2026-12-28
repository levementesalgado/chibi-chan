#!/usr/bin/env python3
"""Treina o tokenizer BPE do chibi-chan em português.

Uso:
    python train/scripts/train_tokenizer.py [--vocab 16384] [--sample-bytes 64_000_000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "data" / "processed" / "corpus.txt"
OUT_DIR = REPO / "artifacts" / "tokenizer"

# Tokens especiais reservados. Os de estado/persona ficam no vocabulário desde já.
SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<|persona|>",
    "<|estado|>",
    "<|memoria|>",
    "<|turno_usuario|>",
    "<|turno_assistente|>",
    "<|controle|>",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--sample-bytes", type=int, default=64_000_000)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    corpus = args.corpus
    out_dir = args.out_dir
    if not corpus.exists():
        print(f"corpus não encontrado: {corpus}", file=sys.stderr)
        return 1

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train([str(corpus)], trainer=trainer)
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"tokenizer-{args.vocab}.json"
    tok.save(str(path))
    meta = {
        "path": str(path.relative_to(REPO)),
        "vocab_size_requested": args.vocab,
        "vocab_size_actual": tok.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
        "model": "BPE ByteLevel",
        "corpus": str(corpus.relative_to(REPO)) if corpus.is_relative_to(REPO) else str(corpus),
    }
    (out_dir / "tokenizer_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sample = "Oi! Tudo bem? Eu sou a chibi-chan, prazer em te conhecer!"
    enc = tok.encode(sample)
    dec = tok.decode(enc.ids)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("tokens:", enc.tokens)
    print("ids:", enc.ids)
    print("decode:", dec)
    assert dec == sample, "round-trip do tokenizer falhou"
    return 0


if __name__ == "__main__":
    sys.exit(main())
