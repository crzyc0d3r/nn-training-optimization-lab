"""fp32 vs mixed precision with torch.autocast.

CPU  : ``torch.autocast(device_type="cpu")`` runs whitelisted ops (conv,
       matmul) in bfloat16.  bf16 keeps fp32's exponent range, so no loss
       scaling is needed.  Support is ISA-dependent: some CPUs run bf16
       inference but cannot run bf16 BACKWARD (oneDNN raises).  This module
       measures whatever the platform supports and reports the rest as
       unsupported instead of pretending.
CUDA : the classic recipe is float16 + ``GradScaler`` -- fp16's 5-bit
       exponent underflows small gradients, so the scaler multiplies the
       loss up before backward and unscales before the step (bfloat16 on
       Ampere+ needs no scaler).  Selected automatically under
       ``--device cuda``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import data
import harness
from model import make_model


def _make_scaler(dev: torch.device):
    if dev.type != "cuda":
        return None  # bf16 on CPU keeps fp32's exponent range: no scaling needed
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:  # older torch spelling
        return torch.cuda.amp.GradScaler()


def run(cfg: harness.BenchConfig) -> harness.Result:
    dev = cfg.dev
    bs = 64 if cfg.quick else 128
    numeric_steps = 20 if cfg.quick else 100
    amp_dtype = torch.bfloat16 if dev.type == "cpu" else torch.float16
    amp_name = str(amp_dtype).replace("torch.", "")

    x, y = data.make_synthetic(512, seed=cfg.seed, device=cfg.device)
    xb, yb = x[:bs], y[:bs]
    reps = 8 if cfg.quick else 20

    def fresh():
        model = make_model(seed=cfg.seed, device=cfg.device)
        opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        return model, opt

    def train_step(model, opt, amp: bool, scaler):
        opt.zero_grad(set_to_none=True)
        if amp:
            with torch.autocast(device_type=dev.type, dtype=amp_dtype):
                loss = F.cross_entropy(model(xb), yb)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        else:
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        return loss

    def measure_train(amp: bool):
        """(time stats, final loss over numeric_steps) or raises RuntimeError."""
        model, opt = fresh()
        scaler = _make_scaler(dev) if amp else None
        t = harness.time_fn(lambda: train_step(model, opt, amp, scaler),
                            warmup=3, repeats=reps, device=dev)
        model, opt = fresh()  # fresh weights so timing warmup does not pollute
        scaler = _make_scaler(dev) if amp else None
        final = None
        for xi, yi in harness.batch_stream(x, y, bs, numeric_steps):
            opt.zero_grad(set_to_none=True)
            if amp:
                with torch.autocast(device_type=dev.type, dtype=amp_dtype):
                    final = F.cross_entropy(model(xi), yi)
                if scaler is not None:
                    scaler.scale(final).backward(); scaler.step(opt); scaler.update()
                else:
                    final.backward(); opt.step()
            else:
                final = F.cross_entropy(model(xi), yi)
                final.backward(); opt.step()
        return t, final.item()

    def measure_infer(amp: bool):
        model, _ = fresh()
        model.eval()

        def fwd():
            with torch.no_grad():
                if amp:
                    with torch.autocast(device_type=dev.type, dtype=amp_dtype):
                        model(xb)
                else:
                    model(xb)

        return harness.time_fn(fwd, warmup=3, repeats=reps, device=dev)

    rows, notes = [], []

    # ---- training step comparison (may be unsupported on this ISA) --------
    t32, loss32 = measure_train(amp=False)
    rows.append(["fp32 train step (fwd+bwd+opt)", harness.fmt_time(t32["mean"]),
                 "1.00x", f"{loss32:.3f}"])
    try:
        tamp, lossamp = measure_train(amp=True)
        rows.append([f"autocast {amp_name} train step",
                     harness.fmt_time(tamp["mean"]),
                     f"{t32['mean'] / tamp['mean']:.2f}x", f"{lossamp:.3f}"])
        notes.append("The loss column is a numerics check: both modes should land in the same neighbourhood after identical batches, not match exactly.")
    except RuntimeError as exc:
        rows.append([f"autocast {amp_name} train step", "unsupported", "-", "-"])
        notes.append(f"HONEST RESULT: {amp_name} training is unsupported on this CPU's ISA -- torch raised: '{exc}'. Forward-only autocast below still runs; on AVX512-BF16/AMX CPUs and on GPUs the train row is measured instead.")

    # ---- inference comparison (runs almost everywhere) --------------------
    i32 = measure_infer(amp=False)
    iamp = measure_infer(amp=True)
    rows.append(["fp32 forward only (no_grad)", harness.fmt_time(i32["mean"]),
                 "1.00x", "-"])
    rows.append([f"autocast {amp_name} forward only",
                 harness.fmt_time(iamp["mean"]),
                 f"{i32['mean'] / iamp['mean']:.2f}x", "-"])

    notes += [
        "CPU autocast = bfloat16; it only pays off with AVX512-BF16/AMX kernels. Below 1.00x on older cores is a real result (cast overhead), not a bug.",
        "GPU recipe (auto-selected under --device cuda, documented in this file): float16 + GradScaler -- fp16's 5-bit exponent underflows small gradients, so the scaler rescales the loss; expect ~1.5-3x on tensor-core GPUs. bfloat16 needs no scaler.",
        "Weights and optimizer state stay fp32 under autocast; only whitelisted ops (conv/matmul) run in the low-precision dtype.",
    ]

    return harness.Result(
        title=f"mixed_precision: batch {bs}, device {dev.type}",
        headers=["mode", "time", "speedup vs fp32",
                 f"loss after {numeric_steps} steps"],
        rows=rows,
        notes=notes,
    )
