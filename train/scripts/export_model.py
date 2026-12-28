#!/usr/bin/env python3
"""Exporta checkpoint.pt do ChibiLM para o formato do runtime Rust.

Gera no diretório de saída:
  model.safetensors  (pesos float32; lm_head omitido se embeddings amarrados)
  config.json        (ModelConfig)
  tokenizer.json     (copiado do tokenizer usado no treino)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path,
                    default=REPO / "artifacts" / "tokenizer" / "tokenizer-16384.json")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    sd = {k: v.detach().cpu().contiguous().float() for k, v in ckpt["model"].items()}
    if cfg.get("tie_embeddings", True) and "lm_head.weight" in sd:
        del sd["lm_head.weight"]
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(args.out / "model.safetensors"), metadata={"step": str(ckpt.get("step", 0))})
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    shutil.copyfile(args.tokenizer, args.out / "tokenizer.json")
    (args.out / "export_meta.json").write_text(
        json.dumps({"step": ckpt.get("step"), "preset": ckpt.get("preset"),
                    "losses_last": (ckpt.get("losses") or [None])[-1],
                    "config": cfg}, indent=2,
                   ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"exportado {len(sd)} tensores para {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
