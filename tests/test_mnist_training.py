import json
import os
import subprocess
import sys

import numpy as np
import pytest

from avalanche import Tensor, is_grad_enabled, nn, no_grad
from avalanche.utils.serialization import load
from experiments import train_mlp_mnist as run


def test_recipe():
    plan = run.Plan()
    net = run.build(plan)
    assert [type(net[i]) for i in range(8)] == [
        nn.Flatten, nn.Linear, nn.ReLU, nn.Dropout, nn.Linear, nn.ReLU, nn.Dropout, nn.Linear]
    assert [net[i].weight.shape for i in (1, 4, 7)] == [(784, 512), (512, 256), (256, 10)]
    assert all(p.dtype == np.float32 for p in net.parameters())
    assert all(not net[i].bias.numpy().any() for i in (1, 4, 7))
    assert net[3].p == net[6].p == .2 and net[3].rng is not net[6].rng
    assert net[1].weight.numpy().std() == pytest.approx(np.sqrt(2/784), rel=.01)
    assert abs(net[7].weight.numpy()).max() <= np.sqrt(6/266)
    assert (plan.epochs, plan.lr, plan.optimizer, plan.batch) == (20, .001, "adam", 128)


def test_evaluate_short_batch():
    class Probe(nn.Module):
        def forward(self, x):
            assert not self.training and not is_grad_enabled()
            sizes.append(len(x))
            return x
    sizes = []
    z = np.tile(np.array([[2., 0.]], np.float32), (1001, 1))
    y = np.zeros(len(z), np.int64)
    y[-1] = 1
    loss, acc, pred = run.evaluate(Probe(), (z, y))
    assert sizes == [1000, 1]
    assert acc == 1000/1001 and pred.shape == y.shape
    assert loss == pytest.approx(np.log1p(np.exp(-2)) + 2/1001)


def test_one_shot(tmp_path, monkeypatch):
    calls = []
    def fake(part):
        calls.append(part)
        return np.zeros((10000, 10), np.float32), np.zeros(10000, np.int64)
    monkeypatch.setattr(run, "load_mnist", fake)
    with pytest.raises(ValueError):
        run.final_test_evaluation(nn.ReLU(), tmp_path, run.Plan(), 19)
    with pytest.raises(ValueError):
        run.final_test_evaluation(nn.ReLU(), tmp_path, run.Plan(epochs=10), 10)
    assert not calls
    run.final_test_evaluation(nn.ReLU(), tmp_path, run.Plan(), 20)
    assert json.loads((tmp_path/"final.json").read_text())["test_acc"] == 1
    assert np.load(tmp_path/"test_predictions.npy").shape == (10000,)
    with pytest.raises(FileExistsError):
        run.final_test_evaluation(nn.ReLU(), tmp_path, run.Plan(), 20)
    assert calls == ["test"]


def test_resume_equivalence(tmp_path):
    code = """
from experiments import _threads
import sys
from pathlib import Path
import numpy as np
from experiments import train_mlp_mnist as run
assert _threads.THREADS == 1
def forbidden(*args):
    raise AssertionError("unexpected test access")
run.load_mnist = forbidden
rng = np.random.default_rng(17)
data = rng.normal(size=(135,28,28)).astype(np.float32), rng.integers(10, size=135)
folder = Path(sys.argv[1])
run.fit(run.Plan(seed=2), data, data, folder, resume=sys.argv[2]=='resume',
        stop_after=int(sys.argv[3]))
"""
    def launch(name, mode, end):
        subprocess.run([sys.executable, "-c", code, str(tmp_path/name), mode, str(end)],
                       env=dict(os.environ, AVALANCHE_THREADS="1"), check=True)

    launch("full", "new", 2)
    launch("repeat", "new", 2)
    launch("split", "new", 1)
    launch("split", "resume", 2)

    def compare(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                compare(a[k], b[k])
        elif isinstance(a, list):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                compare(x, y)
        elif isinstance(a, np.ndarray):
            assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())
        else:
            assert a == b

    base = load(tmp_path/"full"/"ckpt.npz")
    assert base["dropout"][0] != base["dropout"][1]
    assert base["scheduler"]["epoch"] == 2 and base["optimizer"]["slots"][0]["step"] == 4
    assert len(base["history"]) == 2
    for name in ["repeat", "split"]:
        state = load(tmp_path/name/"ckpt.npz")
        for key in ("model", "dropout", "loader", "optimizer", "scheduler", "initial"):
            compare(base[key], state[key])
        for a, b in zip(base["history"], state["history"], strict=True):
            assert a[:6] == b[:6]
        assert len((tmp_path/name/"log.csv").read_text().splitlines()) == 3


def test_validation_plans():
    from experiments.ablations import PLANS, GROUPS
    assert len(PLANS) == 11
    assert set(PLANS) == set.union(*(set(v) for v in GROUPS.values()))
    assert all("baseline" in names for names in GROUPS.values())
    assert all(p.seed == 0 and p.epochs == 10 for p in PLANS.values())
    assert len(set(PLANS.values())) == 11
    assert {p.dropout for p in PLANS.values()} == {0., .2, .5}
    assert {p.init for p in PLANS.values()} == {"he", "xavier", "normal", "zeros"}
    assert {p.lr for p in PLANS.values() if p.optimizer=="adam"} == {.001,.0001,.01}
