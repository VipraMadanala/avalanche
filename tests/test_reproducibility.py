import json
import os
import subprocess
import sys

import pytest


def run_child(code, threads=None):
    env = dict(os.environ, PYTHONUTF8="1")
    if threads is None:
        env.pop("AVALANCHE_THREADS", None)
    else:
        env["AVALANCHE_THREADS"] = str(threads)
    return subprocess.check_output([sys.executable, "-c", code], env=env, text=True)


def test_pin_before_import():
    from experiments.config import THREADS
    assert THREADS in (4, 6, 8, 12, 16)
    code = """
import os, sys, json
from experiments import _threads
assert 'numpy' not in sys.modules
print(json.dumps([os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')]))
"""
    for count in (None, 4, 6, 8, 12, 16):
        assert json.loads(run_child(code, count)) == [str(count or THREADS)] * 3


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_single_thread_bitwise_repeat(seed):
    code = """
from experiments import _threads
from avalanche import backend as be
assert _threads.THREADS == 1
be.seed(SEED)
x = be.rng_for('data').normal(size=(64, 32))
w = be.rng_for('init').normal(size=(32, 4))
for step in range(10):
    w -= 0.01 * x.T @ (x @ w) / len(x)
print(w.tobytes().hex())
"""
    script = code.replace("SEED", str(seed))
    assert run_child(script, 1) == run_child(script, 1)


def test_sweep_summary():
    from experiments.thread_sweep import best_threads
    assert best_threads({4: [1, 1, 200], 6: [2, 2, 2]}) == 4


def test_sweep_resume_preserves_original_metadata(tmp_path, monkeypatch):
    from experiments import thread_sweep as sweep
    from experiments._metadata import save_json

    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep.config, "SEEDS", (0,))
    directory = tmp_path / "seed0"
    original = {"timestamp": "original", "config": sweep.PLAN, "seed": 0, "wall_seconds": 18}
    save_json(directory / "meta.json", original)
    for n in sweep.COUNTS:
        row = dict(threads=n, ms=[n]*20, median_ms=n)
        save_json(directory / f"threads{n}.json", row)
    sweep.sweep(resume=True)
    assert json.loads((directory / "meta.json").read_text())["timestamp"] == "original"


@pytest.mark.parametrize("run,overlay", [
    ("thread_sweep", "961cc777-2547-4f9d-8174-7d86181b8a7a"),
    ("thread_sweep_best_performance", "ded574b5-45a0-4f42-8737-46345c09c238"),
])
def test_measured_medians_and_power(run, overlay):
    from pathlib import Path
    from math import isfinite
    from experiments.config import THREADS

    root = Path(__file__).resolve().parents[1] / "results" / run

    def load(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    # Compute the middle pair independently of the experiment's median function.
    def middle(values):
        ordered = sorted(values)
        i = len(ordered) // 2
        return (ordered[i-1] + ordered[i]) / 2

    pooled = {n: [] for n in [4, 6, 8, 12, 16]}
    for seed in (0, 1, 2):
        meta = load(f"seed{seed}/meta.json")
        assert meta["ac_status"] == 1 and meta["overlay"] == overlay
        assert meta["seed"] == seed
        assert meta["config"] == dict(shape=[2048, 2048], dtype="float32",
                                      warmup=5, timed=20, counts=list(pooled))
        for n in pooled:
            row = load(f"seed{seed}/threads{n}.json")
            assert row["threads"] == n and len(row["ms"]) == 20
            assert all(isfinite(x) and x > 0 for x in row["ms"])
            assert middle(row["ms"]) == row["median_ms"]
            pooled[n].extend(row["ms"])
    medians = {str(n): middle(v) for n, v in pooled.items()}
    winner = int(min(medians, key=medians.get))
    assert load("summary.json") == dict(median_ms=medians, threads=winner)
    if run == "thread_sweep_best_performance":
        assert THREADS == winner
        for stage in ("before", "after"):
            power = load("power.json")[stage]
            assert power["overlay"] == overlay and power["ac_status"] == 1


def test_sweep_refuses_overwrite(tmp_path, monkeypatch):
    from experiments import thread_sweep as sweep

    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    (tmp_path / "summary.json").write_text("{}")
    monkeypatch.setattr(sweep.config, "SEEDS", ())
    with pytest.raises(FileExistsError):
        sweep.sweep(resume=False)


def test_resume_rejects_invalid_timings(tmp_path, monkeypatch):
    from experiments import thread_sweep as sweep
    from experiments._metadata import save_json

    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep.config, "SEEDS", (0,))
    monkeypatch.setattr(sweep, "COUNTS", (4,))
    save_json(tmp_path / "seed0/meta.json",
              dict(config=sweep.PLAN, seed=0, wall_seconds=2))
    save_json(tmp_path / "seed0/threads4.json", dict(threads=4, ms=[-1]*20, median_ms=-1))
    with pytest.raises(ValueError):
        sweep.sweep(resume=True)


def test_archive_run_has_no_invented_git_revision(tmp_path, monkeypatch):
    from experiments import _metadata
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_metadata, "_machine", lambda: {"cpu": "test"})
    info = _metadata.metadata(0, 1, {})
    assert info["commit"] is None and info["dirty"] is None
