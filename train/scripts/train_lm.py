#!/usr/bin/env python3
"""Treino do ChibiLM do zero (protótipo em CPU/GPU pequena).

Exemplo (smoke test):
    python train/scripts/train_lm.py --preset smoke --steps 50 --out artifacts/smoke
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train" / "src"))
from chibi.model import ChibiLM, ModelConfig  # noqa: E402

TOKENS_BIN = REPO / "artifacts" / "data" / "tokens.bin"
META = REPO / "artifacts" / "data" / "tokens_meta.json"

PRESETS = {
    # ~1.8M params (não-embedding) — só para validar o pipeline em CPU.
    "smoke": dict(dim=128, n_layers=4, n_heads=4, n_kv_heads=2, ffn_dim=352, max_seq_len=128),
    # ~8,6M params totais (4,4M não-embedding) — protótipo rápido.
    "tiny": dict(dim=256, n_layers=6, n_heads=4, n_kv_heads=2, ffn_dim=704, max_seq_len=256),
    # ~19M params totais (vocab 16k) — protótipo de conversa em CPU.
    "poc": dict(dim=384, n_layers=8, n_heads=6, n_kv_heads=2, ffn_dim=1024, max_seq_len=256),
    # ~45M params totais — alvo do Muse (7,8 GiB, 4 cores EPYC AVX-512).
    "mid": dict(dim=512, n_layers=12, n_heads=8, n_kv_heads=2, ffn_dim=1536, max_seq_len=256),
    # ~100M params totais — limite prático do Muse com checkpointing.
    "large": dict(dim=768, n_layers=14, n_heads=12, n_kv_heads=2, ffn_dim=2048, max_seq_len=256),
}


def load_tokens(path: Path):
    meta = json.loads(META.read_text())
    arr = np.memmap(path, dtype=np.dtype(meta["dtype"]), mode="r")
    return arr, meta


def get_batch(data, batch_size: int, seq_len: int):
    max_start = len(data) - seq_len - 1
    starts = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def lr_at(step: int, total: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * ratio))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="smoke")
    ap.add_argument("--tokens", type=Path, default=TOKENS_BIN)
    ap.add_argument("--out", type=Path, default=REPO / "artifacts" / "smoke")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recalcula ativações no backward (menos RAM, ~20-30%% mais tempo)")
    ap.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw",
                    help="sgd guarda só 1 estado (momentum) em vez dos 2 do AdamW")
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-seq-len", type=int, default=0, help="sobrescreve o preset")
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    data, meta = load_tokens(args.tokens)
    vocab_size = int(meta.get("vocab_size", 16384))
    cfg_dict = dict(PRESETS[args.preset])
    if args.max_seq_len:
        cfg_dict["max_seq_len"] = args.max_seq_len
    cfg = ModelConfig(
        vocab_size=vocab_size, grad_checkpointing=args.grad_checkpointing, **cfg_dict
    )
    model = ChibiLM(cfg)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        print(f"retomado de {args.resume}")

    if args.optimizer == "sgd":
        opt = torch.optim.SGD(
            model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
        )
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
        )
    args.out.mkdir(parents=True, exist_ok=True)
    n_params = model.num_params()
    print(
        f"preset={args.preset} params={n_params:,} (não-embedding {model.num_params(True):,}) "
        f"tokens={len(data):,} batch={args.batch_size}x{cfg.max_seq_len} "
        f"grad_accum={args.grad_accum} ckpt={args.grad_checkpointing} "
        f"opt={args.optimizer} steps={args.steps} threads={torch.get_num_threads()}"
    )
    model.train()
    t0 = time.time()
    losses = []
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.min_lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(data, args.batch_size, cfg.max_seq_len)
            _, loss = model(x, y)
            (loss / args.grad_accum).backward()
            loss_acc += loss.item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        losses.append(loss_acc)
        if step % args.log_every == 0 or step == args.steps - 1:
            dt = time.time() - t0
            tok_s = args.batch_size * cfg.max_seq_len * (step + 1) / max(dt, 1e-6)
            print(
                f"step {step:4d}/{args.steps} loss {loss_acc:.4f} lr {lr:.2e} "
                f"{dt:.1f}s {tok_s:.0f} tok/s",
                flush=True,
            )
    ckpt = {
        "model": model.state_dict(),
        "config": cfg.to_dict(),
        "step": args.steps,
        "losses": losses,
        "preset": args.preset,
    }
    torch.save(ckpt, args.out / "checkpoint.pt")
    (args.out / "train_meta.json").write_text(
        json.dumps(
            {
                "preset": args.preset,
                "config": cfg.to_dict(),
                "params_total": n_params,
                "params_non_embedding": model.num_params(True),
                "steps": args.steps,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "grad_checkpointing": args.grad_checkpointing,
                "optimizer": args.optimizer,
                "first_loss": losses[0] if losses else None,
                "last_loss": losses[-1] if losses else None,
                "min_loss": min(losses) if losses else None,
                "seconds": round(time.time() - t0, 2),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # Amostra rápida de geração (não é eval; só sanity check).
    ids = torch.tensor([[meta.get("bos_id", 1)]] if meta.get("bos_id") is not None else [[1]])
    out = model.generate(ids, max_new_tokens=24, temperature=0.8, top_k=40)
    print("amostra ids:", out[0].tolist())
    print(f"checkpoint: {args.out / 'checkpoint.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
