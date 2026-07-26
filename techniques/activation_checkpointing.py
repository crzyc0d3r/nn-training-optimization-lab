"""Activation checkpointing: trade recompute time for activation memory.

``torch.utils.checkpoint.checkpoint_sequential`` splits the conv stack into
segments; during forward only each segment's INPUT is kept, and interior
activations are recomputed during backward.  Less memory, more compute.

Both sides of the trade are measured:
* memory  -- bytes entering autograd's default save-for-backward path
  (saved_tensors_hooks, unique storages).  Checkpointed segments bypass that
  path, so the drop is exactly the activations that no longer stay alive.
* compute -- forward+backward wall time, which rises because backward re-runs
  each segment's forward.
Correctness is checked too: gradients must match the baseline.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F

import data
import harness
from model import make_model


def run(cfg: harness.BenchConfig) -> harness.Result:
    # checkpoint (correctly) warns that inputs do not require grad; the
    # parameters inside still do, which is the case we are measuring.
    warnings.filterwarnings("ignore",
                            message=".*None of the inputs have requires_grad.*")
    width = 32 if cfg.quick else 64
    depth = 6
    bs = 32 if cfg.quick else 64
    x, y = data.make_synthetic(bs, seed=cfg.seed, device=cfg.device)
    model = make_model(width=width, depth=depth, seed=cfg.seed, device=cfg.device)

    def fwd_bwd(ckpt_segments: int):
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x, checkpoint_segments=ckpt_segments), y).backward()

    # -- correctness reference from the plain run
    fwd_bwd(0)
    ref = [p.grad.detach().clone() for p in model.parameters()]

    def grad_diff() -> float:
        return max((p.grad - r).abs().max().item()
                   for p, r in zip(model.parameters(), ref))

    # -- memory proxy
    def saved(ckpt_segments: int):
        model.zero_grad(set_to_none=True)
        with harness.measure_saved_activation_bytes() as meter:
            loss = F.cross_entropy(model(x, checkpoint_segments=ckpt_segments), y)
        loss.backward()  # finish outside the meter so recompute is not counted
        return meter

    reps = 3 if cfg.quick else 5
    rows, t_base = [], None
    for label, segs in [("baseline (keep all activations)", 0),
                        ("checkpoint_sequential, 3 segments", 3),
                        ("checkpoint_sequential, 2 segments", 2)]:
        fwd_bwd(segs)
        check = "reference" if segs == 0 else f"max |grad diff| = {grad_diff():.2e}"
        m = saved(segs)
        t = harness.time_fn(lambda: fwd_bwd(segs), warmup=1, repeats=reps,
                            device=cfg.dev)
        if t_base is None:
            t_base = t["mean"]
        rows.append([label, harness.fmt_bytes(m.bytes), m.count,
                     harness.fmt_time(t["mean"]),
                     f"{t['mean'] / t_base:.2f}x", check])
    return harness.Result(
        title=(f"activation_checkpointing: depth-{depth} CNN (width {width}), "
               f"batch {bs}, forward+backward"),
        headers=["mode", "autograd-saved bytes", "tensors saved",
                 "fwd+bwd time", "time vs baseline", "gradient check"],
        rows=rows,
        notes=[
            "Memory metric = bytes captured by autograd's default save-for-backward path (saved_tensors_hooks, unique storages). Checkpointed segments stash only boundary tensors via their own mechanism and recompute the rest, so those bytes disappear from the metric.",
            "tracemalloc cannot see libtorch's C++ allocations and CPU RSS is smeared by allocator caching -- hence this exact proxy instead of a resident-memory delta.",
            "The price is visible in the time column: backward re-runs each segment's forward (roughly one extra forward overall, independent of segment count).",
            "The 2- and 3-segment rows nearly tie, and the measurement explains why: torch's checkpoint_sequential intentionally leaves the LAST segment uncheckpointed (backward consumes it immediately). With 6 blocks: 3 segments = 2 stored boundaries + 2 live blocks; 2 segments = 1 boundary + 3 live blocks. Segment count trades stored boundaries against the transient recompute peak (invisible to this forward-side metric); ~sqrt(depth) segments is the classic balance.",
            "Real-world use is on GPUs, where the freed VRAM buys bigger batches or deeper models; use_reentrant=False is the modern API and is what runs here.",
        ],
    )
