"""Benchmark techniques.

Every module in this package exposes one function::

    run(cfg: harness.BenchConfig) -> harness.Result

benchmark.py imports the module by name and renders the Result as a table.
Adding a new technique = adding one file here with a run() function and
listing its name in benchmark.TECHNIQUES.
"""
