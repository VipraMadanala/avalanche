"""Exercise fresh output roots on synthetic arrays only."""
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import ablations, error_analysis, plot_curves, train_mlp_mnist as train
from experiments import verify_mnist, prepare_data


def test_fresh_run_resume_and_ablation(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    archived = Path("results/mlp_mnist/seed0/final.json")
    archived.parent.mkdir(parents=True)
    archived.write_text("original")
    calls = []
    monkeypatch.setattr(train, "metadata", lambda *a: {
        "ac_status": 1, "power_mode": "Best performance", "threads": 16,
        "config": a[2]})
    monkeypatch.setattr(train, "blas_threads", lambda: 16)
    monkeypatch.setattr(train, "_machine", lambda: {})
    x = np.random.default_rng(99).normal(size=(5, 28, 28)).astype(np.float32)
    y = np.arange(5, dtype=np.int64)
    monkeypatch.setattr(train, "partitions", lambda: ((x,y), (x,y), {}))

    def synthetic(part):
        calls.append(part)
        return np.zeros((10000,28,28), np.float32), np.zeros(10000, np.int64)

    monkeypatch.setattr(train, "load_mnist", synthetic)
    original = train.fit

    def interrupt(*args, **kwargs):
        original(*args, **kwargs, stop_after=1)
        raise InterruptedError

    cli = ["--output-root", "runs/trial"]
    monkeypatch.setattr(train, "fit", interrupt)
    with pytest.raises(InterruptedError):
        train.main(["--seed", "0", *cli])
    main = Path("runs/trial/mlp_mnist/seed0")
    assert (main/"ckpt.npz").is_file() and calls == []
    monkeypatch.setattr(train, "fit", original)
    train.main(["--seed", "0", *cli, "--resume"])
    assert json.loads((main/"final.json").read_text())["epoch"] == 20
    assert len((main/"log.csv").read_text().splitlines()) == 21
    train.main(["--seed", "0", *cli, "--resume"])
    with pytest.raises(FileExistsError):
        train.main(["--seed", "0", *cli])
    ablations.main(["baseline", *cli])
    ablations.main(["baseline", *cli, "--resume"])
    ab = Path("runs/trial/ablations/baseline")
    assert (ab/"weights.npz").is_file() and not list(ab.glob("test*"))
    assert calls == ["test"] and archived.read_text() == "original"


def test_analysis_and_plot_routing(tmp_path, monkeypatch):
    seen = []
    root = tmp_path/"nested"/"trial"
    cli = ["--output-root", str(root)]
    monkeypatch.setattr(plot_curves, "main_curves", seen.append)
    monkeypatch.setattr(plot_curves, "ablation_curves", seen.append)
    monkeypatch.setattr(error_analysis, "analyze", seen.append)
    monkeypatch.setattr(verify_mnist, "verify", seen.append)
    plot_curves.main(["--kind", "mnist", *cli])
    plot_curves.main(["--kind", "ablations", *cli])
    error_analysis.main(cli)
    verify_mnist.main(cli)
    assert seen == [root/"mlp_mnist", root/"ablations", root/"mlp_mnist", root]


def test_archive_protection(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="archive"):
        train.main(["--seed", "1", "--output-root", "runs/../results"])
    with pytest.raises(ValueError, match="archive"):
        plot_curves.main(["results/mlp_mnist", "--kind", "mnist"])
    with pytest.raises(ValueError, match="archive"):
        error_analysis.main(["--output-root", "results/subfolder"])


def test_mnist_only_cache_route(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prepare_data, "verify", lambda root, name: dict(
        counts={}, sha256="fixture", name=name))
    prepare_data.main(["--mnist-only", "--verify-only", "--output-root", "runs/trial"])
    report = json.loads(Path("runs/trial/prepare_data/verification.json").read_text())
    assert list(report["verified"]) == ["mnist"]
    assert not Path("results").exists()


def test_render_synthetic_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli = ["--output-root", "runs/trial"]
    root = Path("runs/trial/mlp_mnist")
    pred = np.arange(10000, dtype=np.int64) % 10
    mistakes = [[i, (i+1)%10] for i in range(24)]
    for seed in range(3):
        folder = root/f"seed{seed}"
        folder.mkdir(parents=True)
        np.save(folder/"test_predictions.npy", pred.astype(np.uint8))
        (folder/"final.json").write_text(json.dumps(
            dict(epoch=2, test_acc=.9976, mistakes=mistakes)))
        (folder/"log.csv").write_text(
            "epoch,train_loss,train_acc,val_loss,val_acc\n1,1,.5,2,.4\n2,.5,.6,.9,.5\n")
    Path("data").mkdir()
    np.savez("data/mnist.npz", x_test=np.zeros((24,28,28), np.uint8))
    plot_curves.main(["--kind", "mnist", *cli])
    error_analysis.main(cli)
    assert (root/"curves.png").is_file()
    for seed in range(3):
        folder = root/f"seed{seed}"
        assert (folder/"errors.png").is_file() and (folder/"confusion.png").is_file()
        assert json.loads((folder/"errors.json").read_text())["display_ids"] == list(range(24))
    assert not Path("results").exists()


@pytest.mark.parametrize("fault", ["missing", "duplicate", "traversal", "schema", "byte", "digest"])
def test_group_corruption(fault):
    import hashlib
    from experiments import records

    path, expected = next(iter(records._inventory().items()))
    blob = (records.ROOT/path).read_bytes()
    doc = json.loads(blob)
    entries = doc["files"]
    key = next(iter(entries))
    if fault == "missing":
        del entries[key]
    elif fault == "duplicate":
        with pytest.raises(ValueError, match="Duplicate"):
            list(records.unpack(b'{"a":1,"a":2}', expected, ""))
        return
    elif fault == "traversal":
        entries["../outside"] = entries.pop(key)
    elif fault == "schema":
        doc["version"] = 2
    else:
        entries[key]["text"] += "x"
    changed = json.dumps(doc).encode()
    # Also exercise inner checks independently of the outer digest.
    digest = records.DIGESTS[path] if fault == "digest" else hashlib.sha256(changed).hexdigest()
    with pytest.raises(ValueError):
        list(records.unpack(changed, expected, digest))


def test_plot_export(tmp_path):
    from experiments import records

    path = records.export(tmp_path/"plots", plots=True)
    assert len(list(path.rglob("log.csv"))) == 18
    assert len(list(path.rglob("final.json"))) == 18
    assert not list(path.rglob("meta.json"))
    for name in records.ABLATIONS:
        rows = (path/"ablations"/name/"log.csv").read_text().splitlines()
        assert len(rows) == 11
    with pytest.raises(FileExistsError):
        records.export(path, plots=True)


def test_reject_stray_test_files(tmp_path):
    from experiments import records

    folder = tmp_path/"results/ablations/zeros"
    folder.mkdir(parents=True)
    (folder/"test.started").touch()
    with pytest.raises(ValueError, match="Unexpected test"):
        records.export(tmp_path/"view", root=tmp_path)
