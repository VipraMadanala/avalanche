"""Run from the project root with python -m experiments.benchmark.microbench."""
from experiments import _runtime
from experiments._outputs import writable

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from experiments import config
from experiments._metadata import metadata, save_json, _machine


def contiguous(a, b):
    return np.ascontiguousarray(a) @ np.ascontiguousarray(b)


def direct(a, b):
    return a @ b


variants = {"contiguous": contiguous, "direct": direct}


def products(rng):
    for m, n in [(784, 512), (512, 256)]:
        x, w, g = (rng.standard_normal(shape, dtype=np.float32)
                   for shape in [(128, m), (m, n), (128, n)])
        yield f"{m}_forward", x, w
        yield f"{m}_input", g, w.T
        yield f"{m}_weight", x.T, g


def run(output, threads):
    writable(output).mkdir(parents=True, exist_ok=False)
    records = {}
    for seed in config.SEEDS:
        meta = metadata(seed, threads, dict(batch=128, dtype="float32", warmup=5, timed=50))
        start = perf_counter()
        rows = {}
        for label, a, b in products(np.random.default_rng(seed)):
            np.testing.assert_allclose(direct(a, b), contiguous(a, b), atol=5e-5, rtol=5e-4)
            samples = rows[label] = {key: [] for key in variants}
            for i in range(-5, 50):
                # Alternate the order to distribute warm-cache and clock effects.
                for key in (variants if i % 2 else reversed(variants)):
                    fn = variants[key]
                    before = perf_counter()
                    fn(a, b)
                    elapsed = perf_counter() - before
                    if i >= 0:
                        samples[key].append(elapsed * 1000)
        meta.update(wall_seconds=perf_counter()-start, end=_machine())
        records[seed] = rows
        save_json(output / f"seed{seed}" / "meta.json", meta)
        save_json(output / f"seed{seed}" / "ms.json", rows)
    medians = {label: {key: median(t for run in records.values() for t in run[label][key])
                       for key in variants} for label in rows}
    totals = {key: sum(pair[key] for pair in medians.values()) for key in variants}
    save_json(output / "summary.json", dict(median_ms=medians, sum_ms=totals))
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output, _runtime.THREADS)
