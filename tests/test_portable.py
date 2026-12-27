"""Exercise ordinary runs without power, model or host-specific thread requirements."""
import json
import os
import subprocess
import sys

import pytest

from experiments import _metadata, ablations, prepare_data, train_mlp_mnist as train


def test_native_and_override():
    env = dict(os.environ, OPENBLAS_NUM_THREADS="3", OMP_NUM_THREADS="2")
    env.pop("AVALANCHE_THREADS", None)
    code = """from experiments import _runtime
import sys,os
assert 'numpy' not in sys.modules
print(_runtime.THREADS, os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'])"""
    for pin, expected in [(None, "None 3 2"), ("1", "1 1 1")]:
        if pin:
            env["AVALANCHE_THREADS"] = pin
        assert subprocess.check_output([sys.executable, "-c", code], env=env,
                                       text=True).strip() == expected


def test_missing_probes(monkeypatch):
    def fail(*args):
        raise OSError("unavailable")
    monkeypatch.setattr(_metadata, "_command", fail)
    monkeypatch.setattr(_metadata, "_windows", fail)
    monkeypatch.setattr(_metadata.platform, "system", lambda: "Windows")
    info = _metadata.metadata(0, None, {})
    assert info["power_mode"] is None and info["ac_status"] is None
    assert info["dirty"] is None and info["commit"] is None


@pytest.mark.parametrize("app,args", [(train, ["--seed","0"]), (ablations, ["baseline"])])
def test_forward_timing_and_resume(app, args, monkeypatch):
    called = []
    monkeypatch.setattr(app, "run", lambda *a, **kw: called.append((a,kw)))
    app.main(args)
    app.main(args+["--strict-timing","--resume"])
    assert [(a[2], kw["strict_timing"]) for a,kw in called] == [(False,False),(True,True)]


def test_timing_verification():
    from experiments.verify_mnist import verify_timing
    old = dict(threads=16, blas_threads=16, ac_status=1, power_mode="Best performance",
               end=dict(ac_status=1, power_mode="Best performance"))
    verify_timing(old)
    verify_timing(dict(strict_timing=False))
    for bad in [dict(old, blas_threads=None), dict(old, end={}), dict(old, threads=2)]:
        with pytest.raises(AssertionError):
            verify_timing(bad)
    with pytest.raises(RuntimeError):
        train.check_timing({})
    train.check_timing(old)


def test_dataset_selection(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(prepare_data, "verify", lambda root, name:
                        seen.append(name) or dict(counts={}, sha256="fake"))
    for args in ([], ["--mnist-only"], ["--all-datasets"]):
        seen.clear()
        prepare_data.main(["--verify-only", *args])
        assert seen == (list(prepare_data.CLASSES) if "--all-datasets" in args else ["mnist"])
    with pytest.raises(SystemExit):
        prepare_data.main(["--mnist-only", "--all-datasets"])


def test_portable_resume_without_host_readings(tmp_path, monkeypatch):
    path = tmp_path/"trial"
    monkeypatch.setattr(train, "metadata", lambda s,t,c: dict(config=c, threads=None))
    monkeypatch.setattr(train, "_machine", lambda: {})
    monkeypatch.setattr(train, "blas_threads", lambda: None)
    monkeypatch.setattr(train, "peak_bytes", lambda: None)
    with pytest.raises(RuntimeError):
        train.run(train.Plan(), path, False, strict_timing=True)
    assert not path.exists()
    monkeypatch.setattr(train, "partitions", lambda: (None,None,{}))
    monkeypatch.setattr(train, "fit", lambda *a,**kw: (_ for _ in ()).throw(InterruptedError))
    with pytest.raises(InterruptedError):
        train.run(train.Plan(), path, False)
    def finish(*args, **kwargs):
        return train.build(train.Plan()), [[1,0,0,0,1]], []
    monkeypatch.setattr(train, "fit", finish)
    train.run(train.Plan(), path, True)
    meta = json.loads((path/"meta.json").read_text())
    assert meta["previous"]["strict_timing"] is False
    assert meta["peak_working_set_bytes"] is None and (path/"final.json").exists()

def test_profile_timing_modes(tmp_path, monkeypatch):
    from experiments import delivery_checks as checks
    monkeypatch.setattr(checks, "metadata", lambda *args: {})
    monkeypatch.setattr(checks, "blas_threads", lambda: None)
    monkeypatch.setattr(checks, "_machine", lambda: {})
    monkeypatch.setattr(checks, "profile", lambda: dict(product_share=.25, median_step_ms=1.))
    args = ["--profile", "--output-root", str(tmp_path)]
    with pytest.raises(RuntimeError):
        checks.main(args+["--strict-timing"])
    checks.main(args)
    info = json.loads((tmp_path/"delivery/profile.json").read_text())["meta"]
    assert info["strict_timing"] is False and info["blas_threads"] is None


def test_default_uses_verified_idx_route(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(prepare_data, "acquire", lambda *a: pytest.fail("Unexpected loader"))
    monkeypatch.setattr(prepare_data, "fallback", lambda name, root: ([], "mock-idx"))
    monkeypatch.setattr(prepare_data, "cache_dataset", lambda root,name,data,source:
                        seen.append((name, source)))
    monkeypatch.setattr(prepare_data, "verify", lambda *args: dict(counts={},sha256="fake"))
    prepare_data.main([])
    assert seen == [("mnist","mock-idx")]

def test_public_evidence_paths_are_protected(tmp_path, monkeypatch):
    from experiments._outputs import writable
    from experiments import overfit, thread_sweep
    from experiments.benchmark import microbench
    monkeypatch.chdir(tmp_path)
    for name in ["results","benchmarks"]:
        with pytest.raises(ValueError, match="archive"):
            writable(tmp_path/name/"new")
        with pytest.raises(ValueError, match="archive"):
            overfit.run(tmp_path/name/"overfit", False)
        with pytest.raises(ValueError, match="archive"):
            microbench.run(tmp_path/name/"layout", 1)
    assert thread_sweep.ROOT.parts[0] == "runs"
