"""nn-training-optimization-lab CLI.

Usage::

    python benchmark.py --all
    python benchmark.py --technique mixed_precision
    python benchmark.py -t batch_size -t dataloader --full
    python benchmark.py --list

Quick mode is the default so every technique finishes in well under a minute
on a laptop CPU; ``--full`` uses larger sizes and budgets.
"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys
import time

import torch

import harness

TECHNIQUES = [
    "batch_size",
    "momentum",
    "mixed_precision",
    "dataloader",
    "grad_accumulation",
    "device_placement",
    "activation_checkpointing",
    "int_transfer",
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark.py",
        description=("Measure classic neural-network training optimizations "
                     "on a small CNN with synthetic data."),
    )
    parser.add_argument("--technique", "-t", action="append", choices=TECHNIQUES,
                        metavar="NAME",
                        help="technique to run (repeatable). One of: "
                             + ", ".join(TECHNIQUES))
    parser.add_argument("--all", action="store_true", help="run every technique")
    parser.add_argument("--full", action="store_true",
                        help="larger sizes and budgets (default is quick mode)")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="torch device to benchmark on (default: auto)")
    parser.add_argument("--seed", type=int, default=1234,
                        help="global RNG seed (default: 1234)")
    parser.add_argument("--list", action="store_true",
                        help="list technique names and exit")
    args = parser.parse_args(argv)

    if args.list:
        print("\n".join(TECHNIQUES))
        return 0

    names = TECHNIQUES if args.all else (args.technique or [])
    if not names:
        parser.print_help()
        return 2

    cfg = harness.BenchConfig(quick=not args.full, device=args.device,
                              seed=args.seed)
    print(f"nn-training-optimization-lab | torch {torch.__version__} "
          f"| python {platform.python_version()}")
    print(f"device={cfg.device} | cuda available={torch.cuda.is_available()} "
          f"| threads={torch.get_num_threads()} "
          f"| mode={'quick' if cfg.quick else 'full'} | seed={cfg.seed}")

    failures = []
    for name in names:
        harness.set_seed(cfg.seed)
        t0 = time.perf_counter()
        try:
            module = importlib.import_module(f"techniques.{name}")
            result = module.run(cfg)
        except Exception as exc:  # keep --all going, but fail loudly at exit
            failures.append(name)
            print(f"\n== {name} ==\nFAILED: {type(exc).__name__}: {exc}")
            continue
        harness.print_result(result)
        print(f"  [{name} finished in {time.perf_counter() - t0:.1f}s]")

    if failures:
        print(f"\nFAILED techniques: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
