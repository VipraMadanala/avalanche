"""Measure float32 matrix products in fresh worker processes."""
if __package__:
    from . import _threads, config
    from ._outputs import writable
    from ._metadata import metadata, save_json
else:
    import _threads
    from _outputs import writable
    import config
    from _metadata import metadata, save_json

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np


COUNTS = (4, 6, 8, 12, 16)
PLAN = dict(shape=[2048, 2048], dtype="float32", warmup=5, timed=20, counts=list(COUNTS))
ROOT = Path("runs/local/thread_sweep")


def best_threads(samples):
    # Compare typical latency across all repetitions and seeds.
    return min(samples, key=lambda count: statistics.median(samples[count]))


def worker(seed):
    # Reuse contiguous operands and output to time only the multiplication.
    rng = np.random.default_rng(seed)
    a, b = (rng.standard_normal(PLAN["shape"], dtype=np.float32) for _ in range(2))
    out = np.empty_like(a)
    for _ in range(PLAN["warmup"]):
        np.matmul(a, b, out=out)
    times = []
    for _ in range(PLAN["timed"]):
        start = time.perf_counter()
        np.matmul(a, b, out=out)
        times.append((time.perf_counter() - start) * 1000)
    # Report only after the last measurement to avoid console overhead.
    print(json.dumps(dict(threads=_threads.THREADS, ms=times)))


def sweep(resume):
    # Keep existing evidence intact when a new measurement is requested.
    if not resume and ((ROOT / "summary.json").exists() or any(ROOT.glob("seed*/*.json"))):
        raise FileExistsError("Choose a new --output directory or use --resume")
    # Keep each seed independent and resume only complete measurements.
    pooled = {n: [] for n in COUNTS}
    for seed in config.SEEDS:
        directory = ROOT / f"seed{seed}"
        start = time.perf_counter()
        meta_path = directory / "meta.json"
        reuse = resume and meta_path.exists()
        if reuse:
            # A completed run retains the conditions under which it was measured.
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["config"] != PLAN or meta["seed"] != seed:
                raise ValueError("Cannot resume a different sweep")
        else:
            # Write provenance before the first worker in case it is interrupted.
            meta = metadata(seed, COUNTS, PLAN)
            meta["wall_seconds"] = 0
            save_json(meta_path, meta)
        elapsed = meta["wall_seconds"]
        for n in COUNTS:
            path = directory / f"threads{n}.json"
            recorded = reuse and path.exists()
            if recorded:
                row = json.loads(path.read_text(encoding="utf-8"))
            else:
                # A new interpreter initializes BLAS with the requested pin.
                env = dict(os.environ, AVALANCHE_THREADS=str(n), PYTHONUTF8="1")
                output = subprocess.check_output(
                    [sys.executable, __file__, "--worker", str(seed)], env=env, text=True)
                row = json.loads(output)
                row["median_ms"] = statistics.median(row["ms"])
            # Validate both fresh and resumed samples before pooling them.
            if (row["threads"] != n or len(row["ms"]) != PLAN["timed"]
                    or not all(math.isfinite(v) and v > 0 for v in row["ms"])
                    or row["median_ms"] != statistics.median(row["ms"])):
                raise ValueError(f"Invalid sweep row: {path}")
            if not recorded:
                save_json(path, row)
                # Preserve the time already spent when resuming a partial seed.
                meta["wall_seconds"] = elapsed + time.perf_counter() - start
                save_json(meta_path, meta)
            pooled[n].extend(row["ms"])
            print(seed, n, row["median_ms"], flush=True)
    # Select one fixed setting without choosing a preferred seed.
    summary = dict(median_ms={str(n): statistics.median(v) for n, v in pooled.items()},
                   threads=best_threads(pooled))
    if resume and (ROOT / "summary.json").exists():
        if json.loads((ROOT / "summary.json").read_text(encoding="utf-8")) != summary:
            raise ValueError("Recorded summary differs from raw measurements")
    else:
        save_json(ROOT / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    # Workers never dispatch further child processes.
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = writable(args.output)
    if args.worker is None:
        sweep(args.resume)
    else:
        worker(args.worker)
