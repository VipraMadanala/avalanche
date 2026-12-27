import json

import numpy as np
import pytest

from avalanche import nn, optim
from reference.optimizers_ref import updates


def test_sgd_live_loss_and_storage():
    p = nn.Parameter([2.])
    opt = optim.SGD([p], .1)
    storage = p._data
    for i in range(100):
        opt.zero_grad()
        assert p.grad is None
        loss = (p*p).sum()
        loss.backward()
        opt.step()
        if i == 0:
            assert p.grad.item() == 4
            assert p.item() == pytest.approx(1.6)
            assert (p*p).sum().item() == pytest.approx(2.56)
        assert p._data is storage
        with pytest.raises(RuntimeError, match="stale"):
            loss.backward()


@pytest.mark.parametrize("kind,kwargs", [
    ("SGD", {}), ("SGD", dict(momentum=.9)), ("SGD", dict(weight_decay=.1)),
    ("SGD", dict(momentum=.8, nesterov=True)),
    ("SGD", dict(momentum=.9, nesterov=True, weight_decay=.07)),
    ("Adam", {}), ("Adam", dict(weight_decay=.03, betas=(.6, .92), eps=.001)),
    ("AdamW", {}), ("AdamW", dict(weight_decay=.2, betas=(.85, .91))),
])
def test_fifty_steps(kind, kwargs):
    rng = np.random.default_rng(141)
    values = [rng.normal(size=s) for s in [(3, 2), (2,), ()]]
    params = [nn.Parameter(a) for a in values]
    ref = updates(kind, values, lr=.013, **kwargs)
    cls = getattr(optim, kind)
    opt = cls(params, lr=.013, **kwargs)
    error = 0.
    for step in range(50):
        grads = [rng.normal(size=a.shape) for a in values]
        for p, g in zip(params, grads):
            p.grad = g.copy()
        ref(grads)
        opt.step()
        for p, a, g in zip(params, values, grads):
            np.testing.assert_array_equal(p.grad, g)
            assert p.dtype == np.float64
            np.testing.assert_allclose(p.data, a, rtol=1e-10, atol=1e-12)
            error = max(error, abs(p.data-a).max())
        if step == 23:
            restored = cls(params, lr=.5)
            restored.load_state_dict(opt.state_dict())
            opt = restored
    print("MEASURE", json.dumps({kind+str(kwargs): float(error)}))


@pytest.mark.parametrize("kind", ["SGD", "Adam", "AdamW"])
def test_missing_gradient(kind):
    p, q = nn.Parameter([2]), nn.Parameter([2])
    opt = getattr(optim, kind)([p, q], lr=.1, weight_decay=.1)
    p.grad = np.ones_like(p.data)
    opt.step()
    assert p.dtype == np.float32 and q.item() == 2
    q.grad = p.grad.copy()
    opt.step()
    assert q.item() == pytest.approx(1.88 if kind != "Adam" else 1.9)


def test_epoch_schedulers():
    p = nn.Parameter([2.])
    opt = optim.SGD([p], .2)
    step = optim.StepLR(opt, 2, .1)
    for rate in [.2, .02, .02, .002]:
        step.step()
        assert opt.lr == pytest.approx(rate)
    opt.lr = .2
    cosine = optim.CosineAnnealingLR(opt, 4, .02)
    for epoch in range(1, 5):
        cosine.step()
        assert opt.lr == pytest.approx(.11 + .09*np.cos(np.pi*epoch/4))
        state = cosine.state_dict()
        cosine = optim.CosineAnnealingLR(opt, 4, .02)
        cosine.load_state_dict(state)
