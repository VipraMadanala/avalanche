"""Recompute published CPU summaries from the per-seed records without training."""
import csv
import json
import math
from statistics import mean, median

import pytest



def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def test_validation_evidence(evidence_root):
    BENCH = evidence_root/"benchmarks"
    MAIN = evidence_root/"results/mlp_mnist"
    folder = BENCH/"validation"
    report = read(folder/"summary.json")
    checks = read(folder/"initial.json")
    gaps = []
    for i in range(3):
        old = MAIN/f"seed{i}"
        config = read(old/"meta.json")["dataset"]
        assert report["meta"]["dataset"] == {k:config[k] for k in
                                              ("mean","std","sha256","split_sha256","seed")}
        original = read(old/"initial.json")
        check = checks[i]
        assert check["seed"] == i and check["first_label"] == original["first_label"]
        assert check["torch_first_logits"] == pytest.approx(original["first_logits"],
                                                           rel=1e-5, abs=2e-5)
        for key in ("torch_loss","avalanche_loss","archived_loss"):
            assert check[key] == pytest.approx(original["loss"], rel=1e-6, abs=1e-6)
        new = rows(folder/f"seed{i}.csv")
        archived = rows(old/"log.csv")
        assert len(new) == len(archived) == 20
        for epoch,(a,b) in enumerate(zip(archived,new,strict=True),1):
            assert int(b["epoch"]) == epoch and float(a["lr"]) == float(b["lr"])
            assert 0 < float(b["epoch_time_s"]) < math.inf
            for part,n in [("train",55000),("val",5000)]:
                hits = n*float(b[f"{part}_acc"])
                assert 0 <= hits <= n and abs(hits-round(hits)) < 1e-8
                assert 0 <= float(b[f"{part}_loss"]) < math.inf
        r = report["runs"][i]
        assert r["seed"] == i and r["torch_validation"] == float(new[-1]["val_acc"])
        assert r["avalanche_validation"] == float(archived[-1]["val_acc"])
        gaps.append(100*(r["avalanche_validation"]-r["torch_validation"]))
        assert r["gap_pp"] == pytest.approx(gaps[-1])
    for name in ["avalanche","torch"]:
        assert report[name+"_mean"] == mean(r[name+"_validation"] for r in report["runs"])
    assert report["gap_pp"] == pytest.approx(mean(gaps))


def test_step_evidence(evidence_root):
    BENCH = evidence_root/"benchmarks"
    folder = BENCH/"steps"
    report = read(folder/"summary.json")
    ratios = []
    for i in range(3):
        trial = report["trials"][i]
        expected = ["torch","avalanche"] if i%2 else ["avalanche","torch"]
        assert trial["order"] == expected and trial["seed"] == i
        a,b = [read(folder/f"{name}{i}.json") for name in ["avalanche","torch"]]
        assert a["blas_threads"] == b["blas_threads"] == b["torch_threads"] == 4
        assert all(a[k] == b[k] for k in ("initial","inputs","dropout"))
        assert a["first_loss"] == pytest.approx(b["first_loss"], rel=1e-6, abs=1e-6)
        for r in [a,b]:
            assert r["seed"] == i and r["meta"]["config"]["warmup"] == 5
            assert len(r["raw_ms"]) == 50 and all(0 < t < math.inf for t in r["raw_ms"])
            assert median(r["raw_ms"]) == r["median_ms"] == trial["median_ms"][r["framework"]]
        ratios.append(a["median_ms"]/b["median_ms"])
        assert ratios[-1] == trial["ratio"]
    assert median(ratios) == report["median_paired_ratio"]
