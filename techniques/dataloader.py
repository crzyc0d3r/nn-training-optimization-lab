"""DataLoader knobs measured honestly: num_workers and pin_memory.

Two synthetic datasets are used: 'light' items only do uint8 -> float32 +
normalise (a few microseconds), 'heavy' items add elementwise passes that
stand in for real augmentation.  Workers cost process startup plus per-batch
IPC, so they only pay off when per-item work dominates -- the light rows are
expected to get SLOWER with workers, and that is the point.

pin_memory allocates page-locked host RAM so H2D copies can be async
(``.to(device, non_blocking=True)``).  Without CUDA there is no H2D copy;
torch warns and ignores the flag.  The True rows below measure that no-op
rather than pretending otherwise.
"""
from __future__ import annotations

import time
import warnings

import torch
from torch.utils.data import DataLoader

import harness
from data import SyntheticImageDataset


def _worker_init(_: int) -> None:
    # One intra-op thread per worker so multiprocessing and threading
    # do not fight over the same cores.
    torch.set_num_threads(1)


def _one_pass(loader: DataLoader) -> float:
    t0 = time.perf_counter()
    sink = 0.0
    for xb, _ in loader:
        sink += float(xb[0, 0, 0, 0])  # touch the batch so nothing is skipped
    return time.perf_counter() - t0


def run(cfg: harness.BenchConfig) -> harness.Result:
    n = 1024 if cfg.quick else 4096
    bs = 64
    heavy_work = 96
    light = SyntheticImageDataset(n, extra_work=0, seed=cfg.seed)
    heavy = SyntheticImageDataset(n, extra_work=heavy_work, seed=cfg.seed)

    combos = [
        ("light", light, 0, False),
        ("light", light, 2, False),
        ("heavy", heavy, 0, False),
        ("heavy", heavy, 2, False),
        ("heavy", heavy, 2, True),
    ]
    if not cfg.quick:
        combos.append(("heavy", heavy, 4, False))

    cuda = torch.cuda.is_available()
    rows = []
    for name, ds, workers, pin in combos:
        kwargs = dict(batch_size=bs, shuffle=False, num_workers=workers,
                      pin_memory=pin)
        if workers > 0:
            kwargs.update(persistent_workers=True, worker_init_fn=_worker_init)
        with warnings.catch_warnings():
            # torch warns (correctly) that pin_memory is ignored without an
            # accelerator; the note below reports it instead of spamming.
            warnings.simplefilter("ignore")
            loader = DataLoader(ds, **kwargs)
            first = _one_pass(loader)                        # includes worker startup
            steady = min(_one_pass(loader) for _ in range(2))
        del loader
        rows.append([name, workers, str(pin), harness.fmt_time(first),
                     harness.fmt_time(steady), f"{n / steady:,.0f}"])

    return harness.Result(
        title=f"dataloader: {n} samples/epoch, batch {bs}",
        headers=["dataset", "workers", "pin_memory", "first epoch",
                 "steady epoch", "steady samples/s"],
        rows=rows,
        notes=[
            f"'light' __getitem__ = uint8->float32 + normalise; 'heavy' adds {heavy_work} elementwise passes standing in for augmentation (decode/crop/jitter).",
            "Workers cost startup (visible as first epoch vs steady epoch) plus per-batch IPC; expect light+2workers to LOSE to light+0 -- workers only pay when per-item work dominates.",
            f"pin_memory only matters with CUDA (this run: cuda available = {cuda}). Without an accelerator torch ignores it, so the True row measures an honest no-op. With CUDA, pinned host memory + .to(device, non_blocking=True) overlaps H2D copies with compute.",
            "Each worker is capped at torch.set_num_threads(1) so intra-op threads do not oversubscribe the cores the workers run on.",
        ],
    )
