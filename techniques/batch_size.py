"""Throughput vs. batch size.

Every training step carries a fixed overhead -- Python bookkeeping, autograd
graph construction, optimizer bookkeeping, kernel dispatch -- plus the
per-sample compute.  Small batches pay the fixed cost every handful of
samples; large batches amortise it.  The benchmark keeps the TOTAL number of
samples per measured pass constant and sweeps only the batch size, so the
samples/s column is directly comparable across rows.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import data
import harness
from model import make_model


def run(cfg: harness.BenchConfig) -> harness.Result:
    sizes = [8, 32, 128] if cfg.quick else [8, 32, 128, 512]
    total = 768 if cfg.quick else 4096
    x, y = data.make_synthetic(total, seed=cfg.seed, device=cfg.device)

    rows, base_rate = [], None
    for bs in sizes:
        steps = total // bs
        model = make_model(seed=cfg.seed, device=cfg.device)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)

        def one_pass():
            for k in range(steps):
                a = (k * bs) % total
                xb, yb = x[a:a + bs], y[a:a + bs]
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(xb), yb).backward()
                opt.step()

        t = harness.time_fn(one_pass, warmup=1, repeats=2 if cfg.quick else 3,
                            device=cfg.dev)
        rate = total / t["mean"]
        if base_rate is None:
            base_rate = rate
        rows.append([bs, steps, harness.fmt_time(t["mean"] / steps),
                     f"{rate:,.0f}", f"{rate / base_rate:.2f}x"])

    return harness.Result(
        title=f"batch_size: full train-step throughput, fixed {total} samples per pass",
        headers=["batch size", "steps/pass", "time/step", "samples/s",
                 f"speedup vs bs={sizes[0]}"],
        rows=rows,
        notes=[
            "Same model, same optimizer, same total samples -- only the batch size changes.",
            "Per-step overhead (Python + autograd bookkeeping + kernel dispatch) is amortised as batches grow: visible going 8 -> 32. Once the CPU's cores saturate, bigger batches stop helping and can even DIP below peak (cache pressure) -- if the largest batch is slowest here, that is a real result on a small CPU, not noise.",
            "On GPU the curve keeps climbing much longer (bigger batches raise hardware utilisation) and ends at an out-of-memory wall -- see grad_accumulation for the workaround.",
            "Throughput is not the whole story: bigger batches mean fewer, less noisy optimizer updates per epoch, which changes convergence (see momentum).",
        ],
    )
