import json

import numpy as np
import pytest

from avalanche import Tensor, nn, optim
from reference.numpy_mlp import objective
from reference.optimizers_ref import updates


def trajectory(kind, dtype):
    rng = np.random.default_rng(9)
    w = [rng.normal(0, .2, size=s) for s in [(6, 11), (11,), (11, 4), (4,)]]
    net = nn.Sequential(nn.Linear(6, 11), nn.ReLU(), nn.Linear(11, 4))
    net[0].weight, net[0].bias, net[2].weight, net[2].bias = [
        nn.Parameter(a.astype(dtype)) for a in w]
    lr = .03 if kind == "SGD" else .002
    opt = getattr(optim, kind)(net.parameters(), lr)
    ref = updates(kind, w, lr)
    actual, expected = [], []
    for _ in range(100):
        x = rng.normal(size=(16, 6))
        y = rng.integers(4, size=16)
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(net(Tensor(x.astype(dtype))), y)
        assert loss.dtype == dtype
        actual.append(loss.item())
        loss.backward()
        opt.step()
        value, grads = objective(x, y, *w)
        expected.append(value)
        ref(grads)
    return np.array(actual), np.array(expected)


@pytest.mark.parametrize("kind,limit", [("SGD", 1e-9), ("Adam", 1e-8)])
def test_trajectory(kind, limit):
    actual, expected = trajectory(kind, np.float64)
    error = abs(actual-expected).max()
    assert error <= limit
    single, _ = trajectory(kind, np.float32)
    relative = abs(single[-1]-actual[-1])/actual[-1]
    assert relative <= 1e-3
    print("MEASURE", json.dumps({kind+"_trajectory": [error, relative]}))
