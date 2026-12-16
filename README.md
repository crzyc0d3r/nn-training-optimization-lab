# Measuring PyTorch training optimizations

A hands-on [PyTorch](https://github.com/pytorch/pytorch) benchmark lab that **measures** the effect of classic
neural-network training optimizations instead of just listing them. One small
CNN, one synthetic dataset, one measurement harness -- and eight toggleable
techniques, each printing a results table you can reproduce on any machine.

[Run the project](#quick-start) · [Code map](#code-map)

## What and why

Training-optimization advice usually arrives as folklore: "use more workers",
"pin your memory", "autocast is free speed". A technique only matters if you
can measure it, and half of these effects flip sign depending on hardware.
This repo turns each claim into an experiment:

* **CPU-runnable** -- everything works on a plain CPU install of torch, so
  anyone can reproduce the tables. Where GPU behaviour differs (it often
  does), the table notes say exactly how and why, instead of pretending the
  CPU numbers transfer.
* **Deterministic** -- data and model init are seeded; two runs see identical
  batches and identical initial weights, so comparisons isolate the technique.
* **Honest** -- when a knob does nothing without CUDA (`pin_memory`), the
  benchmark measures the nothing and says so. When an ISA cannot run bf16
  backward, the table reports `unsupported` with the exact error rather than
  skipping quietly.

## Quick start

```bash
pip install -r requirements.txt
# or, for a lean CPU-only build:
pip install torch --index-url https://download.pytorch.org/whl/cpu

python benchmark.py --all                     # every technique, quick sizes
python benchmark.py --technique mixed_precision
python benchmark.py -t batch_size -t dataloader   # repeatable flag
python benchmark.py --all --full              # larger sizes and budgets
python benchmark.py -t momentum --device cuda # on a CUDA machine
python benchmark.py --list
```

Quick mode is the default; the full `--all` sweep finishes in ~30-60 s even on
a small 2-core CPU box. `--full` raises sizes and budgets.

## Code map

| File | What it does |
|---|---|
| [`benchmark.py`](benchmark.py) | CLI entry point: choose techniques, quick/full mode, device, seed; renders each `Result` as a table |
| [`harness.py`](harness.py) | Shared measurement kit: `BenchConfig`/`Result`, seeding, warmup+repeat timing with CUDA sync, the saved-activation-bytes memory proxy, deterministic batch streams, table printing |
| [`model.py`](model.py) | `SmallCNN` -- plain Conv+ReLU blocks (deliberately no BatchNorm/Dropout so gradient-accumulation and checkpointing comparisons are exact), with optional `checkpoint_sequential` forward |
| [`data.py`](data.py) | Synthetic dataset: per-class prototype images + noise (learnable, downloads nothing), float32 and uint8 variants, plus a `Dataset` whose per-item work is tunable |
| [`techniques/__init__.py`](techniques/__init__.py) | Package contract: every module exposes `run(cfg) -> Result` |
| [`techniques/batch_size.py`](techniques/batch_size.py) | Train-step throughput vs batch size at a fixed total sample count |
| [`techniques/momentum.py`](techniques/momentum.py) | SGD vs SGD+momentum vs AdamW on a fixed step budget with identical init and batch order |
| [`techniques/mixed_precision.py`](techniques/mixed_precision.py) | fp32 vs `torch.autocast` -- bfloat16 on CPU, float16+`GradScaler` on CUDA; degrades to a forward-only comparison where the ISA cannot train in bf16 |
| [`techniques/dataloader.py`](techniques/dataloader.py) | `num_workers` and `pin_memory` across light and heavy per-item work |
| [`techniques/grad_accumulation.py`](techniques/grad_accumulation.py) | Micro-batch accumulation: measured gradient equivalence and activation-memory reduction |
| [`techniques/device_placement.py`](techniques/device_placement.py) | `torch.rand(n, device=dev)` vs create-then-move; the forced-copy row isolates the extra hop |
| [`techniques/int_transfer.py`](techniques/int_transfer.py) | Move uint8 then normalise vs normalise then move float32: exact byte counts and copy-stage timings |
| [`techniques/activation_checkpointing.py`](techniques/activation_checkpointing.py) | `torch.utils.checkpoint.checkpoint_sequential`: activation bytes saved vs recompute time, plus a gradient-equality check |
| [`requirements.txt`](requirements.txt) | The single dependency: `torch>=2.2` (CPU build is enough) |
| [`.gitignore`](.gitignore) | Caches, virtualenvs, checkpoints, results |
| [`README.md`](README.md) | This file |

## How it fits together

![Measuring PyTorch training optimizations · Architecture and data flow](docs/architecture.svg)

`benchmark.py` builds a `BenchConfig`, imports the requested technique
modules, and prints the `Result` each one returns. Every technique reuses the
same seeded model factory and synthetic data, and all timing/memory numbers
flow through `harness.py` (warmup passes, repeated timed runs, device sync).

## How things are measured

* **Time**: `harness.time_fn` runs warmup iterations first, then several timed
  repeats around `time.perf_counter()`, synchronising the device when it is
  CUDA. Tables report means; machine-to-machine variance is expected.
* **Memory**: CPU tensors are invisible to `tracemalloc` (libtorch allocates
  outside the Python allocator) and resident-set deltas are smeared by
  allocator caching. Instead, `harness.measure_saved_activation_bytes` hooks
  `torch.autograd.graph.saved_tensors_hooks` and counts unique storages that
  autograd stashes for backward -- exact for what actually stays alive, and
  identical in behaviour on CPU and GPU. Checkpointed regions bypass the
  default save path, which is precisely what makes the before/after
  comparison fair.
* **Fairness**: optimizer and precision comparisons rebuild the model from the
  same seed and replay the identical batch sequence, so only the technique
  under test changes.

## Honest notes (where CPU results differ from GPU expectations)

* **batch_size**: on CPU the win is per-step overhead amortisation, and once
  the cores saturate, bigger batches stop helping -- on a small machine the
  largest batch can even be the slowest (cache pressure). On GPU throughput
  keeps climbing with batch size until you hit the out-of-memory wall.
* **mixed_precision**: CPU autocast means bfloat16, and it only pays off with
  AVX512-BF16/AMX kernels. Some ISAs (e.g. `avx2_vnni_2`) cannot run bf16
  *backward* at all -- the table then reports the train row as `unsupported`
  with torch's exact error and measures forward-only autocast instead. The
  GPU recipe (float16 + `GradScaler`, ~1.5-3x on tensor cores) is implemented
  and auto-selected under `--device cuda`, but is *described*, not measured,
  on a CPU box.
* **dataloader**: workers only pay off when per-item work dominates; for cheap
  items the IPC + startup overhead makes them slower (measured, not assumed).
  `pin_memory=True` does nothing without CUDA -- torch warns and ignores it,
  and the benchmark shows that honest no-op. With CUDA, pinned memory enables
  async `.to(device, non_blocking=True)` copies that overlap with compute.
* **device_placement**: `.to()` to the *same* device is a free alias, so the
  CPU stand-in for the create-then-transfer mistake is a forced
  `copy=True` (second allocation + memcpy). On CUDA the gap is much larger
  because the moved bytes cross PCIe; those rows are measured automatically
  when a GPU is present.
* **grad_accumulation**: gradients match the big-batch reference only because
  the model has no BatchNorm -- batch-statistics layers see the micro-batch
  and break exact equivalence. On a saturated CPU the accumulated variant can
  even be *faster* (cache effects); on GPU expect a small dispatch overhead
  instead. The memory column is the point.
* **activation_checkpointing**: the memory metric is the autograd-saved-bytes
  proxy above, not RSS. The measurement also exposes an implementation detail:
  `checkpoint_sequential` leaves the last segment uncheckpointed, so 2 vs 3
  segments trade "stored boundaries" against "live final blocks" and can tie.
* **int_transfer**: on CPU both buffers live in the same RAM, so only the copy
  stage shows the 4x byte cut (measured above 4x here thanks to cache
  effects); the full-pipeline totals converge because normalising costs the
  same on either side. On GPU the copy crosses PCIe, so shipping uint8 and
  normalising on-device is close to a straight 4x transfer win.
* **momentum**: convergence-per-step at one learning rate per optimizer, not a
  tuned shootout; the observed plateau-escape ordering (SGD < momentum <
  AdamW) is a classic pattern, not a universal ranking.

## Sample output

From one small 2-core CPU runner (quick mode; your absolute numbers will
differ, the *shapes* should not):

```text
== batch_size: full train-step throughput, fixed 768 samples per pass ==
batch size | steps/pass | time/step | samples/s | speedup vs bs=8
-----------+------------+-----------+-----------+----------------
8          | 96         | 6.63 ms   | 1,206     | 1.00x
32         | 24         | 28.70 ms  | 1,115     | 0.92x
128        | 6          | 128.96 ms | 993       | 0.82x

== grad_accumulation: effective batch 128 via 4 micro-batches of 32 ==
strategy           | batch in flight | autograd-saved bytes/fwd | time/update | time vs direct | gradient check
-------------------+-----------------+--------------------------+-------------+----------------+---------------------------
direct 1 x 128     | 128             | 65.9 MiB                 | 127.13 ms   | 1.00x          | reference
accumulated 4 x 32 | 32              | 17.7 MiB                 | 107.98 ms   | 0.85x          | max |grad diff| = 8.76e-07

== mixed_precision: batch 64, device cpu ==
mode                           | time        | speedup vs fp32 | loss after 20 steps
-------------------------------+-------------+-----------------+--------------------
fp32 train step (fwd+bwd+opt)  | 55.88 ms    | 1.00x           | 2.291
autocast bfloat16 train step   | unsupported | -               | -
fp32 forward only (no_grad)    | 17.37 ms    | 1.00x           | -
autocast bfloat16 forward only | 17.19 ms    | 1.01x           | -
```

Even the "failures" are findings: that runner's ISA cannot do bf16 backward,
its largest batch loses to cache pressure, and gradient accumulation cut
activation memory 3.7x while reproducing the reference gradient to 9e-07.

## Extending the lab

Add a file under `techniques/` exposing
`run(cfg: harness.BenchConfig) -> harness.Result`, then list its module name
in `benchmark.TECHNIQUES`. Reuse `make_model`, `data.make_synthetic`, and the
harness timers so your numbers stay comparable with everything else.
