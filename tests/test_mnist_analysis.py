import json

import numpy as np
import pytest

from experiments import error_analysis, stability_demo
from experiments.train_mlp_mnist import Plan



def test_confused_pairs():
    truth = np.array([0, 0, 1, 1, 2, 2, 2, 2, 3])
    pred = np.array([1, 1, 0, 1, 1, 1, 1, 1, 4])
    matrix, pairs = error_analysis.confusions(truth, pred)
    assert matrix[1, 1] == 1 and matrix[0, 1] == 2 and matrix[1, 0] == 1
    assert pairs == [[1, 2, 4], [0, 1, 3], [3, 4, 1]]


def test_stability():
    result = stability_demo.demo()
    assert result["naive"] in ("nan", "inf")
    assert result["stable"] == result["avalanche"] == 2000.
    assert result["gradient"] == [[1., 0., -1.]]


def test_weighted_training_metrics(tmp_path, monkeypatch):
    from experiments import train_mlp_mnist as run
    from avalanche import Tensor
    import avalanche.optim as optim

    # Freeze a known model so that sample weighting has a closed-form answer.
    monkeypatch.setattr(run, "optimizer", lambda p, net: optim.SGD(net.parameters(), lr=0.))
    x = np.random.default_rng(98).normal(size=(129,28,28)).astype(np.float32)
    y = np.arange(len(x)) % 10
    plan = Plan(dropout=0.)
    z = run.build(plan)(Tensor(x)).numpy().astype(np.float64)
    model, rows, _ = run.fit(plan, (x,y), (x,y), tmp_path, stop_after=1)
    expected = np.mean(np.logaddexp.reduce(z, axis=1) - z[np.arange(len(x)), y])
    assert rows[0][1] == pytest.approx(expected, rel=1e-6)
    assert rows[0][2] == np.mean(z.argmax(1) == y)


def test_completed_resume_never_reads_data(tmp_path, monkeypatch):
    from experiments import train_mlp_mnist as run
    from dataclasses import asdict
    (tmp_path/"final.json").write_text("{}")
    (tmp_path/"meta.json").write_text(json.dumps(
        {"config": {"plan": asdict(Plan()), "test": True}}))
    monkeypatch.setattr(run, "load_mnist", lambda *a: pytest.fail("unexpected split access"))
    run.run(Plan(), tmp_path, True, test=True)
    (tmp_path/"final.json").rename(tmp_path/"test.started")
    with pytest.raises(RuntimeError, match="previously started"):
        run.run(Plan(), tmp_path, True, test=True)
