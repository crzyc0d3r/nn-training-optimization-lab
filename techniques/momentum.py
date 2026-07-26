"""Optimizer update rules at a fixed step budget: SGD vs SGD+momentum vs AdamW.

Fairness contract: every optimizer starts from bit-identical weights (same
seed, model rebuilt per row) and sees the identical batch sequence.  The only
thing that changes is the update rule, so differences in the loss columns are
attributable to momentum / adaptive scaling and nothing else.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

import data
import harness
from model import make_model


def run(cfg: harness.BenchConfig) -> harness.Result:
    steps = 45 if cfg.quick else 200
    bs = 64
    x, y = data.make_synthetic(1024, seed=cfg.seed, device=cfg.device)
    stream = harness.batch_stream(x, y, bs, steps)

    configs = [
        ("SGD (lr=0.05)", lambda p: torch.optim.SGD(p, lr=0.05)),
        ("SGD + momentum=0.9", lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9)),
        ("AdamW (lr=2e-3)", lambda p: torch.optim.AdamW(p, lr=2e-3)),
    ]
    marks = [max(1, steps // 4), steps // 2, steps]

    rows = []
    for name, make_opt in configs:
        model = make_model(seed=cfg.seed, device=cfg.device)  # identical init
        opt = make_opt(model.parameters())
        losses = []
        t0 = time.perf_counter()
        for xb, yb in stream:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        harness.sync(cfg.dev)
        wall = time.perf_counter() - t0
        tail = sum(losses[-5:]) / min(5, len(losses))
        rows.append([name]
                    + [f"{losses[m - 1]:.3f}" for m in marks]
                    + [f"{tail:.3f}", harness.fmt_time(wall)])

    return harness.Result(
        title=f"momentum: convergence in a fixed budget of {steps} steps (batch {bs})",
        headers=["optimizer"] + [f"loss@{m}" for m in marks]
                + ["avg last 5", "wall time"],
        rows=rows,
        notes=[
            "Identical init (same seed) and identical batch order for every row; only the update rule differs.",
            "Momentum accumulates a velocity along persistent gradient directions -- same cost per step as plain SGD, visibly faster descent.",
            "This seed starts on the classic softmax plateau: plain SGD barely moves in the budget, momentum builds enough velocity to start escaping, and AdamW's per-parameter scaling powers through the tiny gradients. With a much longer budget this momentum lr eventually overshoots -- try --full and watch.",
            "AdamW adds per-parameter scaling; it usually wins per step here but pays a little more wall time per update.",
            "This is convergence-per-step at ONE learning-rate choice each, not a tuned shootout -- rankings can flip with different lrs/schedules.",
        ],
    )
