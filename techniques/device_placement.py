"""Where a tensor is born matters: on-device creation vs create-then-move.

``torch.rand(n, device=dev)`` materialises the tensor directly where it will
be used.  ``torch.rand(n).to(dev)`` (or ``.cuda()``) first fills memory on the
CPU and then ships every byte across.  On CUDA that ship is a PCIe hop; on
CPU->CPU ``.to`` is a free alias -- so the forced-copy row below
(``.to('cpu', copy=True)``) is the honest CPU stand-in for the extra
allocation + copy you pay when the devices really differ.
"""
from __future__ import annotations

import torch

import harness


def run(cfg: harness.BenchConfig) -> harness.Result:
    dev = cfg.dev
    n = 1 << 23 if cfg.quick else 1 << 25  # 8M / 32M float32 elements
    payload = n * 4

    variants = []
    variants.append((f"torch.rand(n, device='{dev.type}')",
                     lambda: torch.rand(n, device=dev),
                     "created in place: one alloc + one fill"))
    if dev.type == "cpu":
        variants.append(("torch.rand(n).to('cpu')",
                         lambda: torch.rand(n).to(dev),
                         "same-device .to() is a FREE alias (no copy)"))
        variants.append(("torch.rand(n).to('cpu', copy=True)",
                         lambda: torch.rand(n).to(dev, copy=True),
                         "forced second alloc + memcpy: the 'extra hop'"))
    else:
        variants.append((f"torch.rand(n).to('{dev.type}')",
                         lambda: torch.rand(n).to(dev),
                         "CPU fill, then every byte over the bus"))

    try:
        torch.empty(8).pin_memory()
        can_pin = True
    except Exception:
        can_pin = False
    if can_pin:
        variants.append(("torch.rand(n).pin_memory()",
                         lambda: torch.rand(n).pin_memory(),
                         "page-locked staging buffer (pricier alloc)"))
    if torch.cuda.is_available() and dev.type != "cuda":
        cud = torch.device("cuda")
        variants.append(("torch.rand(n, device='cuda')",
                         lambda: torch.rand(n, device=cud),
                         "GPU kernel fills; nothing crosses PCIe"))
        variants.append(("torch.rand(n).cuda()",
                         lambda: torch.rand(n).cuda(),
                         "CPU fill + full PCIe transfer"))

    sync_dev = torch.device("cuda") if torch.cuda.is_available() else dev
    rows, base = [], None
    for name, fn, what in variants:
        t = harness.time_fn(fn, warmup=2, repeats=5 if cfg.quick else 8,
                            device=sync_dev)
        if base is None:
            base = t["mean"]
        gbs = payload / t["mean"] / 1e9
        rows.append([name, harness.fmt_time(t["mean"]),
                     f"{t['mean'] / base:.2f}x", f"{gbs:.1f} GB/s", what])

    notes = [
        ".to()/.cuda() on a tensor ALREADY on the target device returns an alias -- free. The cost people mean by 'create then transfer' is the second allocation plus the copy, isolated by the copy=True row on CPU.",
        "On CUDA the gap is much larger: torch.rand(n, device='cuda') launches one GPU fill kernel, while torch.rand(n).cuda() does a CPU fill AND pushes "
        + harness.fmt_bytes(payload)
        + " over PCIe (~10-25 GB/s effective). Run with a CUDA build to see those rows measured.",
        "Same rule for zeros/ones/empty/randn and for loading checkpoints: pass device= at creation (or map_location) instead of creating on CPU and moving.",
    ]
    if not can_pin:
        notes.append("pin_memory() needs an accelerator build/runtime; unavailable here, so it is reported as absent rather than faked.")
    else:
        notes.append("Pinned (page-locked) memory allocates slower but is the prerequisite for async non_blocking H2D copies.")

    return harness.Result(
        title=f"device_placement: materialising {harness.fmt_bytes(payload)} of float32 on '{dev.type}'",
        headers=["pattern", "time", "vs direct", "payload/time", "what happens"],
        rows=rows,
        notes=notes,
    )
