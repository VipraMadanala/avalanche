"""Check the recorded Windows experiment files without loading MNIST or fitting a model."""
import csv
from dataclasses import asdict
import json
import math

import numpy as np
import pytest

from experiments.ablations import PLANS
from experiments.error_analysis import confusions, read_decisions
from experiments.train_mlp_mnist import Plan


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.mark.parametrize("name", ["seed0", "seed1", "seed2", "repeat0", *PLANS])
def test_recorded_run(name, evidence_root):
    ABLATIONS = evidence_root/"results/ablations"
    MAIN = evidence_root/"results/mlp_mnist"
    main = name.startswith("seed")
    if name in PLANS:
        folder, plan = ABLATIONS/name, PLANS[name]
    else:
        folder, plan = MAIN/name, Plan(seed=int(name[-1]))
    meta = read_json(folder/"meta.json")
    init = read_json(folder/"initial.json")
    final = read_json(folder/"final.json")
    with (folder/"log.csv").open(encoding="utf8") as f:
        rows = [{k: float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    assert meta["config"]["plan"] == asdict(plan)
    assert meta["config"]["test"] is main
    assert meta["threads"] == meta["blas_threads"] == 16
    assert meta["config"]["dtype"] == "float32"
    assert meta["config"]["eval_batch"] == 1000
    assert meta["dataset"]["seed"] == 12345
    assert meta["dataset"]["counts"] == {"train":55000,"val":5000,"test":10000}
    np.testing.assert_allclose([meta["dataset"]["standardized_mean"],
                                meta["dataset"]["standardized_std"]], [0.,1.], atol=1e-6)
    assert meta["wall_seconds"] > 0 and meta["peak_working_set_bytes"] > 0
    assert meta["ac_status"] == 1 and meta["power_mode"] == "Best performance"
    assert init["loss"] == pytest.approx(math.log(10)+init["spread"]-init["target_advantage"],
                                         rel=1e-6)
    assert len(rows) == final["epoch"] == len(meta["timings"]) == plan.epochs
    for i, (row, t) in enumerate(zip(rows, meta["timings"], strict=True)):
        assert row["epoch"] == i+1 and t["samples"] == 55000 and t["steps"] == 430
        expected = plan.lr*(1+math.cos(math.pi*i/plan.epochs))/2
        assert row["lr"] == pytest.approx(expected, rel=1e-12, abs=1e-15)
        assert row["epoch_time_s"] >= t["train_s"] > t["median_step_s"] > 0
        for part, n in (("train",55000), ("val",5000)):
            assert math.isfinite(row[part+"_loss"]) and row[part+"_loss"] >= 0
            count = row[part+"_acc"]*n
            assert 0 <= count <= n and abs(count-round(count)) < 1e-8
    assert ((MAIN if main else folder)/"curves.png").read_bytes().startswith(b"\x89PNG")
    if main:
        truth, pred = read_decisions(folder)
        errors = read_json(folder/"errors.json")
        matrix, pairs = confusions(truth, pred)
        np.testing.assert_array_equal(matrix, errors["matrix"])
        assert pairs == errors["most_confused"]
        assert matrix.trace()/10000 == final["test_acc"]
        assert final["test_acc"] >= .975
    else:
        assert not list(folder.glob("test*"))
        assert set(final) == {"epoch", "val_loss", "val_acc"}
        assert final["val_acc"] == rows[-1]["val_acc"] and final["val_loss"] == rows[-1]["val_loss"]


def test_cross_seed_consistency(evidence_root):
    MAIN = evidence_root/"results/mlp_mnist"
    labels = [read_decisions(MAIN/f"seed{i}")[0] for i in range(3)]
    assert all(np.array_equal(labels[0], other) for other in labels[1:])
    with (MAIN/"seed0"/"log.csv").open(encoding="utf8") as f:
        original = float(list(csv.DictReader(f))[-1]["val_acc"])
    assert abs(original - read_json(MAIN/"repeat0"/"final.json")["val_acc"]) <= .0015


def test_reported_statistics(evidence_root):
    ABLATIONS = evidence_root/"results/ablations"
    MAIN = evidence_root/"results/mlp_mnist"
    summary = read_json(MAIN/"summary.json")
    scores = [read_json(MAIN/f"seed{i}"/"final.json")["test_acc"] for i in range(3)]
    assert math.isclose(summary["accuracy_mean"], sum(scores)/3, abs_tol=1e-15)
    for ddof, key in enumerate(("population_std", "sample_std")):
        assert math.isclose(summary[key], np.std(scores, ddof=ddof), abs_tol=1e-15)
    assert len(summary["runs"]) == 15
    for name, row in summary["runs"].items():
        folder = (ABLATIONS if name in PLANS else MAIN)/name
        data = read_json(folder/"meta.json")
        with (folder/"log.csv").open(encoding="utf8") as f:
            times = [float(r["epoch_time_s"]) for r in csv.DictReader(f)]
        assert np.median(times) == pytest.approx(row["median_epoch_s"], abs=1e-12)
        steps = [t["median_step_s"] for t in data["timings"]]
        assert np.median(steps)*1000 == pytest.approx(row["median_of_epoch_step_medians_ms"], abs=1e-12)
