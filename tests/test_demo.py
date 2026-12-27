"""The demo must run even when private training files are absent."""
import hashlib
import json
import zipfile

import numpy as np
import pytest

from avalanche.utils.serialization import save
from experiments import demo
from experiments.train_mlp_mnist import build, Plan


def test_demo_without_private_assets(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(demo, "live", lambda *a: pytest.fail("unexpected inference"))
    demo.main([])
    text = capsys.readouterr().out
    assert "digraph Avalanche" in text and "gradcheck" in text
    assert "Live validation unavailable" in text and "--assets" in text
    assert "Test replay" in text and text.count("replay row") == 20
    assert "2000.0" in text
    with pytest.raises(SystemExit):
        demo.main(["--assets", "missing.zip"])


def test_live_bundle_and_integrity(monkeypatch, tmp_path, capsys):
    seed = tmp_path/"seed0"
    seed.mkdir()
    weights = seed/"weights.npz"
    save(weights, build(Plan()).state_dict())
    examples = tmp_path/"validation.npz"
    pixels = np.arange(20*784, dtype=np.uint8).reshape(20,28,28)
    labels = np.arange(20, dtype=np.int64)%10
    np.savez(examples, images=pixels, labels=labels)
    info = dict(mean=[.1], std=[.3], split_sha256="abc")
    (seed/"meta.json").write_text(json.dumps({"dataset": info}))
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path/"summary.json").write_text(json.dumps(dict(
        runs={"seed0": dict(weights_sha256=digest(weights))})))
    monkeypatch.setattr(demo, "ARCHIVE", tmp_path)
    record = dict(validation_sha256=digest(examples), **info)
    monkeypatch.setattr(demo, "record", lambda: record)
    package = tmp_path/"model.zip"
    for corrupt in ("", "weights.npz", "validation.npz"):
        with zipfile.ZipFile(package, "w") as z:
            for path in (weights, examples):
                z.writestr(path.name, b"bad" if path.name == corrupt else path.read_bytes())
            z.writestr("preprocessing.json", json.dumps(record))
        if corrupt:
            with pytest.raises(ValueError, match="checksum"):
                demo.live(package)
        else:
            demo.live(package)
            assert capsys.readouterr().out.count("live row") == 20


def test_graph_and_dry_training(capsys):
    from pathlib import Path
    dot = demo.graph()
    assert dot.strip() == (Path(__file__).resolve().parents[1]/"docs/graph.dot").read_text().strip()
    demo.synthetic(1)
    assert "Synthetic epoch 1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        demo.main(["--train-epochs", "-1"])
