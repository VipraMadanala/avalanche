"""Verify completed training artifacts without loading images or invoking a model."""
if __name__ == "__main__":
    from experiments import _runtime

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median, pstdev, stdev

import numpy as np

from avalanche.utils.serialization import load
from experiments.ablations import PLANS
from experiments.train_mlp_mnist import Plan
from experiments._metadata import save_json


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_timing(meta):
    # Archived records predate this flag and always used the strict conditions.
    if meta.get("strict_timing") is False:
        return
    assert meta.get("threads") == 16
    assert meta.get("end", {}).get("ac_status") == meta.get("ac_status") == 1
    assert meta.get("power_mode") == meta["end"].get("power_mode") == "Best performance"
    assert meta["blas_threads"] == 16


def inspect_run(folder, plan):
    """Check configuration, stored arrays, epoch metrics and optimizer progress."""
    meta = read(folder/"meta.json")
    final = read(folder/"final.json")
    ckpt = load(folder/"ckpt.npz")
    weights = load(folder/"weights.npz")
    assert len(weights) == 6 and sum(w.size for w in weights.values()) == 535818
    assert ckpt["plan"] == meta["config"]["plan"] == asdict(plan)
    assert ckpt["scheduler"]["epoch"] == plan.epochs
    assert ckpt["loader"]["cursor"] == 0 and ckpt["loader"]["order"] is None
    for name, w in weights.items():
        assert w.dtype == np.float32 and np.isfinite(w).all()
        assert np.array_equal(w, ckpt["model"][name])
    assert ckpt["dropout"][0] != ckpt["dropout"][1]
    if plan.optimizer in ("adam", "adamw"):
        for slot in ckpt["optimizer"]["slots"]:
            assert slot["step"] == 430*plan.epochs
            assert np.isfinite(slot["m"]).all() and np.isfinite(slot["v"]).all()
    with (folder/"log.csv").open(encoding="utf8") as stream:
        rows = [list(map(float, r)) for r in list(csv.reader(stream))[1:]]
    assert rows == ckpt["history"] and ckpt["initial"] == read(folder/"initial.json")
    assert ckpt["timings"] == meta["timings"] and len(rows) == plan.epochs
    verify_timing(meta)
    step = median(t["median_step_s"] for t in meta["timings"])
    peak = meta.get("peak_working_set_bytes")
    clean = None if meta.get("dirty") is None else not meta["dirty"]
    result = dict(epochs=len(rows), validation_accuracy=rows[-1][4], first_epoch_s=rows[0][-1],
                  median_epoch_s=median(r[-1] for r in rows), median_of_epoch_step_medians_ms=step*1000,
                  wall_s=meta["wall_seconds"], peak_MiB=peak/2**20 if peak else None,
                  start_loss=ckpt["initial"]["loss"], weights_sha256=digest(folder/"weights.npz"),
                  checkpoint_sha256=digest(folder/"ckpt.npz"), clean=clean)
    if folder.name.startswith("seed"):
        assert (folder/"test.started").is_file()
        result.update(test_accuracy=final["test_acc"], test_loss=final["test_loss"],
                      errors=len(final["mistakes"]),
                      predictions_sha256=digest(folder/"test_predictions.npy"))
    else:
        assert not list(folder.glob("test*"))
        assert final["val_acc"] == rows[-1][4]
    print(folder.name, rows[-1][4], result["median_epoch_s"], result["peak_MiB"])
    return result


def verify(output_root):
    """Compare the repeated validation run and summarize the three prespecified seeds."""
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    root = output_root/"mlp_mnist"
    runs = [(root/f"seed{s}", Plan(seed=s)) for s in range(3)]
    runs.append((root/"repeat0", Plan()))
    runs.extend((output_root/"ablations"/k, v) for k, v in PLANS.items())
    summary = {folder.name: inspect_run(folder, plan) for folder, plan in runs}
    test = [summary[f"seed{i}"]["test_accuracy"] for i in range(3)]
    delta = summary["repeat0"]["validation_accuracy"]-summary["seed0"]["validation_accuracy"]
    a, b = [load(root/key/"ckpt.npz") for key in ("seed0","repeat0")]
    same = [k for k, w in a["model"].items() if w.tobytes() == b["model"][k].tobytes()]
    metrics = [r[:6] for r in a["history"]] == [r[:6] for r in b["history"]]
    record = dict(accuracy_mean=mean(test), population_std=pstdev(test), sample_std=stdev(test),
                  repeat_validation_delta_pp=100*delta, repeat_identical_arrays=same,
                  repeat_metrics_identical=metrics)
    print(record)
    save_json(root/"summary.json", dict(record, runs=summary))


def main(argv=None):
    from experiments._outputs import add_root, writable

    parser = argparse.ArgumentParser()
    add_root(parser)
    args = parser.parse_args(argv)
    verify(writable(args.output_root))


if __name__ == "__main__":
    main()
