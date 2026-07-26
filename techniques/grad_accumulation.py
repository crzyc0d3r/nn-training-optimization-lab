"""Gradient accumulation: a large *effective* batch in a small memory budget.

Instead of one forward/backward over B samples, run B/k micro-batches of k
samples, scale each micro-loss by 1/num_chunks, and call backward on each --
gradients ADD, so after the last micro-batch ``p.grad`` equals the full-batch
mean-loss gradient and one optimizer step is taken.

Two things are measured, not asserted:
1. correctness -- max |grad difference| vs the direct large batch, and
2. memory -- bytes autograd saves during a forward, which scale with the
   batch that is actually in flight (the micro-batch), not the effective one.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import data
import harness
from model import make_model


def _saved_bytes_for_forward(model, xb, yb):
    with harness.measure_saved_activation_bytes() as meter:
        loss = F.cross_entropy(model(xb), yb)
    loss.backward()  # complete backward so the graph (and storages) are freed
    model.zero_grad(set_to_none=True)
    return meter


def run(cfg: harness.BenchConfig) -> harness.Result:
    big = 128 if cfg.quick else 256
    chunks = 4
    micro = big // chunks
    x, y = data.make_synthetic(big, seed=cfg.seed, device=cfg.device)
    model = make_model(seed=cfg.seed, device=cfg.device)

    def full_update():
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()

    def accum_update():
        model.zero_grad(set_to_none=True)
        for i in range(0, big, micro):
            loss = F.cross_entropy(model(x[i:i + micro]), y[i:i + micro]) / chunks
            loss.backward()

    # -- correctness: same gradient either way (params never change: no step)
    full_update()
    ref = [p.grad.detach().clone() for p in model.parameters()]
    accum_update()
    diff = max((p.grad - r).abs().max().item()
               for p, r in zip(model.parameters(), ref))

    # -- memory proxy: activation bytes alive during one forward
    m_full = _saved_bytes_for_forward(model, x, y)
    m_micro = _saved_bytes_for_forward(model, x[:micro], y[:micro])

    reps = 3 if cfg.quick else 5
    t_full = harness.time_fn(full_update, warmup=1, repeats=reps, device=cfg.dev)
    t_acc = harness.time_fn(accum_update, warmup=1, repeats=reps, device=cfg.dev)

    rows = [
        [f"direct 1 x {big}", big, harness.fmt_bytes(m_full.bytes),
         harness.fmt_time(t_full["mean"]), "1.00x", "reference"],
        [f"accumulated {chunks} x {micro}", micro, harness.fmt_bytes(m_micro.bytes),
         harness.fmt_time(t_acc["mean"]),
         f"{t_acc['mean'] / t_full['mean']:.2f}x",
         f"max |grad diff| = {diff:.2e}"],
    ]
    return harness.Result(
        title=f"grad_accumulation: effective batch {big} via {chunks} micro-batches of {micro}",
        headers=["strategy", "batch in flight", "autograd-saved bytes/fwd",
                 "time/update", "time vs direct", "gradient check"],
        rows=rows,
        notes=[
            f"Each micro-loss is scaled by 1/{chunks} so summed gradients equal the full-batch mean-loss gradient exactly (up to float32 noise -- see the measured diff).",
            f"Activation memory follows the batch in flight: the accumulated variant keeps ~1/{chunks} of the activations alive per forward. Same effective batch, fraction of the memory.",
            "Exact equivalence holds ONLY because this model has no BatchNorm; batch-statistics layers see the micro-batch, not the effective batch, and break it.",
            "On GPU expect a small time overhead (extra dispatches) as the price of fitting a batch past the OOM wall. On an already-saturated CPU the small forwards can even be FASTER (friendlier cache behaviour) -- the memory column is the point here, not the speed column.",
        ],
    )
