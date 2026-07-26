"""Measurement utilities shared by every technique.

Design rules:

* Every benchmark seeds Python/torch RNGs (``set_seed``) so data and model
  init are reproducible run to run.
* Every timing goes through ``time_fn``: warmup passes first, then several
  timed repeats, with device synchronisation when the device is CUDA.
* Memory for CPU torch tensors is invisible to ``tracemalloc`` (libtorch
  allocates outside the Python allocator), and resident-set deltas are
  polluted by allocator caching.  The memory proxy used here instead counts
  bytes entering autograd's save-for-backward path via
  ``torch.autograd.graph.saved_tensors_hooks`` -- exact for what autograd
  keeps alive, and it behaves identically on CPU and GPU.
"""
from __future__ import annotations

import gc
import random
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

# --------------------------------------------------------------------------- config


@dataclass
class BenchConfig:
    """Knobs every technique receives from the CLI."""

    quick: bool = True   # small sizes/budgets (default); --full flips this
    device: str = "cpu"
    seed: int = 1234

    @property
    def dev(self) -> torch.device:
        return torch.device(self.device)


@dataclass
class Result:
    """What a technique's run() returns; benchmark.py renders it."""

    title: str
    headers: list
    rows: list
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------- rng / device


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device: torch.device | None = None) -> None:
    """Barrier before reading the clock; a no-op on CPU, mandatory on CUDA."""
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)


# --------------------------------------------------------------------------- timing


def time_fn(fn, *, warmup: int = 2, repeats: int = 5,
            device: torch.device | None = None) -> dict:
    """Call ``fn`` ``warmup`` times untimed, then ``repeats`` times timed.

    Returns a dict with mean/min/max/std in seconds plus the raw samples.
    """
    for _ in range(warmup):
        fn()
    sync(device)
    gc.collect()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        sync(device)
        samples.append(time.perf_counter() - t0)
    return {
        "mean": statistics.fmean(samples),
        "min": min(samples),
        "max": max(samples),
        "std": statistics.pstdev(samples) if len(samples) > 1 else 0.0,
        "samples": samples,
    }


# --------------------------------------------------------------------------- memory proxy


@dataclass
class SavedTensorMeter:
    bytes: int = 0
    count: int = 0
    _seen: set = field(default_factory=set)


@contextmanager
def measure_saved_activation_bytes():
    """Count bytes autograd stashes for backward during the covered forward.

    Unique-storage accounting: a storage saved by several ops (an activation
    consumed by two consumers, a weight saved next to its input) is counted
    once.  Tensors saved inside a ``torch.utils.checkpoint`` region go through
    checkpoint's own pack hooks instead of the default path, so they are NOT
    counted -- which is exactly what makes this a fair before/after metric
    for activation checkpointing.
    """
    meter = SavedTensorMeter()

    def pack(t):
        meter.count += 1
        try:
            st = t.untyped_storage()
            key = (st.data_ptr(), st.nbytes())
            if key not in meter._seen:
                meter._seen.add(key)
                meter.bytes += st.nbytes()
        except Exception:
            # Exotic tensors without a storage: fall back to the tensor size.
            meter.bytes += t.numel() * t.element_size()
        return t

    def unpack(t):
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield meter


# --------------------------------------------------------------------------- data helpers


def batch_stream(x, y, batch_size: int, steps: int):
    """A deterministic list of (x, y) slices, cycling through the data.

    Slices are views (no copies), so every consumer sees the identical batch
    order -- important when two configurations must be compared fairly.
    """
    n = x.shape[0]
    if n < batch_size:
        raise ValueError(f"dataset of {n} samples is smaller than batch size {batch_size}")
    out, start = [], 0
    for _ in range(steps):
        if start + batch_size > n:
            start = 0
        out.append((x[start:start + batch_size], y[start:start + batch_size]))
        start += batch_size
    return out


# --------------------------------------------------------------------------- formatting


def fmt_time(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.2f} s"


def fmt_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB"):
        if abs(n) < 1024.0:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.2f} GiB"


def print_result(res: Result) -> None:
    print()
    print(f"== {res.title} ==")
    cells = [[str(c) for c in row] for row in res.rows]
    widths = [
        max(len(h), *(len(row[i]) for row in cells)) if cells else len(h)
        for i, h in enumerate(res.headers)
    ]
    print(" | ".join(h.ljust(w) for h, w in zip(res.headers, widths)))
    print("-+-".join("-" * w for w in widths))
    for row in cells:
        print(" | ".join(c.ljust(w) for c, w in zip(row, widths)))
    for note in res.notes:
        print(f"  note: {note}")
