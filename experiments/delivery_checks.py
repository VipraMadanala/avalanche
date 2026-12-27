"""Recompute gradient discrepancies, saved error overlap and synthetic step timings."""
from experiments import _runtime

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from avalanche import Tensor, nn
from avalanche.ops import linalg
from experiments._metadata import metadata, save_json, _machine
from experiments._outputs import add_root, writable
from experiments.error_analysis import read_decisions
from experiments.train_mlp_mnist import Plan, build, optimizer, blas_threads, peak_bytes


def overlap(truth, predictions):
    """Count indices missed by exactly one, two or three models, irrespective of wrong class."""
    masks = np.stack([p != truth for p in predictions])
    frequency = masks.sum(axis=0)
    pairs = {f"{i}-{j}": int((masks[i] & masks[j]).sum())
             for i, j in [(0,1), (0,2), (1,2)]}
    return dict(counts=masks.sum(axis=1).tolist(), pairwise=pairs,
                any_seed=int((frequency > 0).sum()), exactly_one=int((frequency == 1).sum()),
                exactly_two=int((frequency == 2).sum()), all_three=int((frequency == 3).sum()))


def saved_overlap(root):
    predictions = []
    for seed in range(3):
        folder = root/f"seed{seed}"
        labels, pred = read_decisions(folder)
        if seed == 0:
            truth = labels
        np.testing.assert_array_equal(truth, labels)
        record = json.loads((folder/"final.json").read_text())
        ids = sorted(i for i, _ in record["mistakes"])
        np.testing.assert_array_equal(ids, np.flatnonzero(pred != labels))
        predictions.append(pred)
    return overlap(truth, predictions)


def gradient_checks():
    # Only the test subprocess imports the reference library. No model timing is compared.
    args = ["-m", "pytest", "-q", "-s", "--strict-markers", "-m", "torch_ref"]
    result = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    if result.returncode or "343 passed" not in result.stdout or "skipped" in result.stdout:
        raise RuntimeError(result.stdout + result.stderr)
    records = {d: {"operations": {}, "layers": {}, "network": {}} for d in ("float32","float64")}
    for line in result.stdout.splitlines():
        for tag in ("C1_RECORD", "LAYER_RECORD", "NETWORK_RECORD"):
            if tag+" " not in line:
                continue
            row = json.loads(line.split(tag+" ", 1)[1])
            dest = records[row["dtype"]]
            if tag == "C1_RECORD":
                # C1 records the forward discrepancy first. Exclude it from gradient maxima.
                dest["operations"].setdefault(row["case"], {})[str(row["seed"])] = row["max_abs"][1:]
            elif tag == "LAYER_RECORD":
                dest["layers"][row["case"]] = row["gradients"]
            else:
                dest["network"] = row["gradients"]
    for dtype, dest in records.items():
        ops = dest["operations"]
        if (len(ops) != 55 or any(set(v) != {"0","1","2"} for v in ops.values())
                or len(dest["layers"]) != 6 or len(dest["network"]) != 6):
            raise ValueError(f"Incomplete {dtype} reference records")
        dest["max_abs"] = dict(operations=max(max(g) for v in ops.values() for g in v.values()),
                               layers=max(max(g) for g in dest["layers"].values()),
                               network=max(dest["network"].values()))
        print(dtype, dest["max_abs"])
    return dict(reference=version("torch"), command="python "+" ".join(args), records=records)


def check_power(info):
    if info.get("ac_status") != 1 or info.get("power_mode") != "Best performance":
        raise RuntimeError("Confirm AC and Best performance before timing")


def profile():
    """Wall share of nine matrix products per synthetic training step, including backward."""
    plan = Plan()
    model = build(plan)
    opt = optimizer(plan, model)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((128,28,28), dtype=np.float32)
    y = rng.integers(10, size=128, dtype=np.int64)
    product = linalg._product

    def timed(a, b):
        start = perf_counter()
        value = product(a, b)
        durations.append(perf_counter()-start)
        return value

    samples = []
    with patch.object(linalg, "_product", timed):
        for step in range(55):
            durations = []
            start = perf_counter()
            opt.zero_grad()
            loss = nn.CrossEntropyLoss()(model(Tensor(x)), y)
            if not np.isfinite(loss.item()):
                raise FloatingPointError(f"Nonfinite synthetic profile loss at step {step}")
            loss.backward()
            opt.step()
            elapsed = perf_counter()-start
            if len(durations) != 9:
                raise RuntimeError("Unexpected matrix operation count")
            if step >= 5:
                samples.append([elapsed, sum(durations)])
    times = np.asarray(samples)
    return dict(columns=["step_s","products_s"], samples=samples,
                median_step_ms=float(1000*np.median(times[:,0])),
                product_share=float(times[:,1].sum()/times[:,0].sum()))


def main(argv=None):
    parser = argparse.ArgumentParser()
    add_root(parser)
    parser.add_argument("--profile", action="store_true", help="Time synthetic Avalanche steps")
    parser.add_argument("--strict-timing", action="store_true")
    args = parser.parse_args(argv)
    target = writable(args.output_root)/"delivery"
    if args.profile:
        info = metadata(0, _runtime.THREADS, dict(data="synthetic", dtype="float32",
                        shape=[128,28,28], model=[784,512,256,10], warmup=5, steps=50,
                        optimizer="Adam", lr=.001, dropout=.2))
        info["blas_threads"] = blas_threads()
        info["strict_timing"] = args.strict_timing
        if args.strict_timing:
            check_power(info)
            if info["blas_threads"] != 16 or _runtime.THREADS != 16:
                raise RuntimeError("Expected 16 OpenBLAS threads")
        start = perf_counter()
        record = profile()
        info.update(wall_seconds=perf_counter()-start, peak_working_set_bytes=peak_bytes(),
                    end=_machine())
        print("Matrix share", record["product_share"], "step ms", record["median_step_ms"])
        save_json(target/"profile.json", dict(meta=info, **record))
    else:
        info = metadata(0, _runtime.THREADS, dict(operation_seeds=[0,1,2],
                        layer_seed=5, network_input_seed=31, network_seed=0))
        errors = saved_overlap(Path("results/mlp_mnist"))
        print("Saved errors", errors)
        save_json(target/"agreement.json", dict(meta=info, overlap=errors, **gradient_checks()))


if __name__ == "__main__":
    main()
