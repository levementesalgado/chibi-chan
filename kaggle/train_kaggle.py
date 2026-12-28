#!/usr/bin/env python3
"""Treino conversa.nucleo no Kaggle T4 (1 ou 2 GPUs com DDP), retomavel, export runtime."""
from __future__ import annotations
import argparse, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train" / "src"))
from chibi.model import ChibiLM, ModelConfig  # noqa: E402

PRESETS = {
    "poc": dict(dim=384, n_layers=8, n_heads=6, n_kv_heads=2, ffn_dim=1024, max_seq_len=512),
    "mid": dict(dim=512, n_layers=12, n_heads=8, n_kv_heads=2, ffn_dim=1536, max_seq_len=512),
    "large": dict(dim=768, n_layers=14, n_heads=12, n_kv_heads=2, ffn_dim=2048, max_seq_len=512),
    "nucleo300": dict(dim=1024, n_layers=20, n_heads=16, n_kv_heads=4, ffn_dim=2816, max_seq_len=512),
}

def batch(data, bs, seq, dev, rng):
    starts = rng.integers(0, len(data) - seq - 1, size=bs)
    x = np.stack([data[s:s+seq] for s in starts]).astype(np.int64)
    y = np.stack([data[s+1:s+seq+1] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(dev, non_blocking=True), torch.from_numpy(y).to(dev, non_blocking=True)

def unwrap(model):
    return model.module if isinstance(model, DDP) else model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="large")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=8, help="por GPU")
    ap.add_argument("--grad-accum", type=int, default=8, help="por GPU")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recalcula ativações no backward (menos VRAM, ~25%% mais lento)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/chibi-conversa"))
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    # torchrun define RANK/LOCAL_RANK/WORLD_SIZE; sem torchrun roda em 1 processo.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        dev = f"cuda:{local_rank}"
    else:
        dev = "cpu"
    ddp = world > 1
    if ddp:
        dist.init_process_group(backend="nccl" if use_cuda else "gloo", rank=rank, world_size=world)

    def log(*a, **k):
        if is_main:
            print(*a, **k, flush=True)

    log("device", dev, torch.cuda.get_device_name(local_rank) if use_cuda else "",
        "| world_size", world, "| ddp", ddp)
    meta = json.loads((REPO / "artifacts/data/tokens_meta.json").read_text())
    data = np.memmap(REPO / "artifacts/data/tokens.bin", dtype=np.dtype(meta["dtype"]), mode="r")
    cfg = ModelConfig(
        vocab_size=int(meta.get("vocab_size", 16384)),
        grad_checkpointing=args.grad_checkpointing,
        **PRESETS[args.preset],
    )
    model = ChibiLM(cfg).to(dev)
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out / "checkpoint.pt"
    start = 0
    ck = None
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        start = int(ck["step"])
        log("retomado step", start)
    if ddp:
        model = DDP(model, device_ids=[local_rank] if use_cuda else None)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1,
                            betas=(0.9, 0.95), fused=(use_cuda and not ddp) or (use_cuda and ddp))
    # AdamW fused funciona em CUDA também sob DDP (params fp32).
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
    rng = np.random.default_rng(args.seed + start + rank * 100003)
    log("preset", args.preset, "params", unwrap(model).num_params(), "tokens", len(data),
        "| tokens/step global", args.batch_size * cfg.max_seq_len * args.grad_accum * world)
    model.train(); t0 = time.time(); losses = []
    for step in range(start, args.steps):
        warm = 200
        lr = args.lr * (step + 1) / warm if step < warm else args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
        for g in opt.param_groups: g["lr"] = lr
        opt.zero_grad(set_to_none=True); acc = 0.0
        for _ in range(args.grad_accum):
            x, y = batch(data, args.batch_size, cfg.max_seq_len, dev, rng)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                _, loss = model(x, y)
            scaler.scale(loss / args.grad_accum).backward(); acc += loss.item() / args.grad_accum
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); losses.append(acc)
        if step % 20 == 0 or step == args.steps - 1:
            log(f"step {step}/{args.steps} loss {acc:.4f} lr {lr:.2e} {time.time()-t0:.0f}s")
        if (step + 1) % args.save_every == 0 or step == args.steps - 1:
            if is_main:
                torch.save({"model": unwrap(model).state_dict(), "optimizer": opt.state_dict(),
                            "scaler": scaler.state_dict(), "config": cfg.to_dict(),
                            "step": step + 1, "preset": args.preset, "loss": acc,
                            "world_size": world}, ckpt_path)
                print("checkpoint", ckpt_path, flush=True)
            if ddp:
                dist.barrier()
    if is_main:
        try:
            from safetensors.torch import save_file
            sd = {
                k: v.detach().cpu().contiguous().float()
                for k, v in unwrap(model).state_dict().items()
                if not (cfg.tie_embeddings and k == "lm_head.weight")
            }
            out_dir = args.out
            save_file(sd, str(out_dir / "model.safetensors"),
                      metadata={"preset": args.preset, "config": json.dumps(cfg.to_dict())})
            (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
            tok_src = REPO / "artifacts" / "tokenizer" / "tokenizer-16384.json"
            if tok_src.exists():
                shutil.copyfile(tok_src, out_dir / "tokenizer.json")
            print("runtime export", out_dir / "model.safetensors", out_dir / "config.json", out_dir / "tokenizer.json")
        except Exception as e:
            print("export runtime falhou", e)
        (args.out / "train_meta.json").write_text(json.dumps({
            "preset": args.preset, "params": unwrap(model).num_params(), "steps": args.steps,
            "grad_checkpointing": args.grad_checkpointing, "world_size": world,
            "last_loss": losses[-1] if losses else None,
            "seconds": round(time.time()-t0, 1)}, indent=2))
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
