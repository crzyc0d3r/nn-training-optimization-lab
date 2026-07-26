"""Normalise before or after the device transfer?  Count the bytes.

Images arrive as uint8.  Converting to float32 multiplies the payload by 4.
If you normalise BEFORE moving to the device, the transfer carries 4x the
bytes; move the raw uint8 and normalise AFTER, and the copy stage shrinks 4x.

On CPU the 'transfer' is modelled as a copy into a preallocated destination
buffer (a RAM->RAM memcpy), which makes the byte counts exact and the copy
stage measurable.  The PCIe implications for GPUs are explained in the notes
-- there the copy is the slow hop, so the 4x byte cut is the whole win.
"""
from __future__ import annotations

import torch

import data
import harness


def run(cfg: harness.BenchConfig) -> harness.Result:
    dev = cfg.dev
    n = 1024 if cfg.quick else 4096
    src8, _ = data.make_synthetic_uint8(n, seed=cfg.seed)

    dst8 = torch.empty_like(src8, device=dev)                     # landing buffers
    dst32 = torch.empty(src8.shape, dtype=torch.float32, device=dev)
    staged32 = src8.to(torch.float32).div_(255.0)                 # pre-normalised
    inner = 8
    reps = 5 if cfg.quick else 10

    def copy_f32():                       # copy stage only, float32 payload
        for _ in range(inner):
            dst32.copy_(staged32)

    def copy_u8():                        # copy stage only, uint8 payload
        for _ in range(inner):
            dst8.copy_(src8)

    def pipeline_f32_first():             # normalise -> move (4x bytes moved)
        for _ in range(inner):
            dst32.copy_(src8.to(torch.float32).div_(255.0))

    def pipeline_u8_first():              # move -> normalise (1x bytes moved)
        for _ in range(inner):
            dst8.copy_(src8)
            _ = dst8.to(torch.float32).div_(255.0)

    tc32 = harness.time_fn(copy_f32, warmup=2, repeats=reps, device=dev)
    tc8 = harness.time_fn(copy_u8, warmup=2, repeats=reps, device=dev)
    tp32 = harness.time_fn(pipeline_f32_first, warmup=2, repeats=reps, device=dev)
    tp8 = harness.time_fn(pipeline_u8_first, warmup=2, repeats=reps, device=dev)

    b32, b8 = dst32.nbytes, dst8.nbytes
    rows = [
        ["float32 first (normalise -> move)", harness.fmt_bytes(b32), "4.00x",
         harness.fmt_time(tc32["mean"] / inner),
         harness.fmt_time(tp32["mean"] / inner)],
        ["uint8 first (move -> normalise)", harness.fmt_bytes(b8), "1.00x",
         harness.fmt_time(tc8["mean"] / inner),
         harness.fmt_time(tp8["mean"] / inner)],
    ]
    copy_ratio = tc32["mean"] / tc8["mean"]
    return harness.Result(
        title=f"int_transfer: batch of {n} x 3 x 32 x 32 images",
        headers=["pipeline", "bytes moved/batch", "relative bytes",
                 "copy stage only", "full pipeline"],
        rows=rows,
        notes=[
            f"The copy stage moves exactly 4x fewer bytes with uint8 ({harness.fmt_bytes(b8)} vs {harness.fmt_bytes(b32)}); measured RAM->RAM copy speedup here: {copy_ratio:.1f}x.",
            "Full-pipeline totals stay close on CPU because the normalise pass costs the same on either side of a RAM->RAM copy -- that is the honest CPU story.",
            "On a GPU the move crosses PCIe (~10-25 GB/s effective), so the 4x byte cut translates almost directly into 4x lower transfer time, and the normalise (x.float().div_(255)) runs on thousands of cores AFTER arrival. Combine with pinned memory + non_blocking=True.",
            "Same reasoning applies to labels/masks: ship the smallest dtype that preserves information, widen on device.",
        ],
    )
