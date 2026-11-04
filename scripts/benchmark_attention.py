"""CUDA training benchmark for global SDPA versus D2 SDPA (no pretrained assets)."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from models.dit.dit import DiT


def measure(args, pattern, gh, gw):
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = DiT(hidden_dim=args.hidden_dim, num_heads=args.num_heads, depth=12,
                patch_size=4, context_dim=args.hidden_dim, use_caption=True,
                local_enhance=True, attention_pattern=pattern,
                window_size=(8, 8)).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    z = torch.randn(args.batch_size, 8, gh * 4, gw * 4, device="cuda")
    style = torch.randn(args.batch_size, 4, args.hidden_dim, device="cuda")
    pooled = style.mean(1)
    caption = torch.randn(args.batch_size, 256, args.hidden_dim, device="cuda")
    mask = torch.zeros(args.batch_size, 256, dtype=torch.bool, device="cuda")
    t = torch.full((args.batch_size,), 500, dtype=torch.long, device="cuda")
    target = torch.randn(args.batch_size, 4, gh * 4, gw * 4, device="cuda")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=args.precision != "fp32"):
            out = model(z, style, pooled, caption, mask, t)
            loss = (out.float() - target).square().mean()
        loss.backward()
        optimizer.step()
        return loss.detach()

    for _ in range(args.warmup):
        step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(args.steps):
        loss = step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = {
        "pattern": pattern, "grid": [gh, gw], "tokens": gh * gw,
        "batch_size": args.batch_size, "precision": args.precision,
        "hidden_dim": args.hidden_dim, "num_heads": args.num_heads,
        "ms_per_step": elapsed * 1000 / args.steps,
        "samples_per_second": args.batch_size * args.steps / elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "loss": loss.item(),
    }
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite benchmark loss")
    # Profile separately so backend inspection does not contaminate timing/peak stats.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    result["attention_operators"] = sorted({e.key for e in prof.key_averages()
                                             if "attention" in e.key.lower()
                                             or "fmha" in e.key.lower()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--num-heads", type=int, default=12)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if min(args.batch_size, args.hidden_dim, args.num_heads, args.steps, args.warmup) <= 0:
        parser.error("All numeric arguments must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required; CPU runs cannot measure fused CUDA attention or GPU memory")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("This GPU does not support bf16; use --precision fp32")
    print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda,
                      "gpu": torch.cuda.get_device_name(),
                      "scope": "DiT training step including AdamW; excludes VAE/style/caption encoders"}))
    for gh, gw in ((16, 32), (16, 64)):
        for pattern in ("global", "local_shift_global"):
            try:
                result = measure(args, pattern, gh, gw)
            except torch.cuda.OutOfMemoryError:
                result = {"pattern": pattern, "tokens": gh * gw, "error": "CUDA out of memory"}
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
