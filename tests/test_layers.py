import json

import numpy as np
import pytest

from avalanche import Tensor, backend as be, nn
from avalanche.utils.gradcheck import gradcheck


class FixedMask:
    def __init__(self, keep):
        self.keep = keep

    def random(self, shape):
        assert shape == self.keep.shape
        return np.where(self.keep, .8, .1)


keep = np.array([[True, False, True], [False, True, True]])
labels = np.array([1, 0])
cases = ["linear", "relu", "dropout", "flatten", "ce"]


def inputs(name, dtype):
    x = np.array([[-1., .4, 2.], [1.5, -.7, .3]], dtype=dtype)
    if name == "linear":
        return x, np.arange(6, dtype=dtype).reshape(3, 2)/4, np.array([.2, -.1], dtype)
    if name == "flatten":
        x = x.reshape(2, 1, 3)
    if name == "extreme":
        x = np.array([[1000, -1000, 0], [50, 50, -50]], dtype)
    return (x,)


def forward(name, arrays):
    x = Tensor(arrays[0], True)
    if name == "linear":
        layer = nn.Linear(3, 2)
        layer.weight, layer.bias = map(nn.Parameter, arrays[1:])
        return layer(x), [x, *layer.parameters()]
    layer = {"relu": nn.ReLU(), "dropout": nn.Dropout(.25, FixedMask(keep)),
             "flatten": nn.Flatten()}.get(name)
    if layer:
        return layer(x), [x]
    return nn.CrossEntropyLoss()(x, labels), [x]


@pytest.mark.parametrize("name", cases)
def test_numerical(name):
    def backward(g, *arrays):
        y, leaves = forward(name, arrays)
        y.backward(g)
        return [p.grad for p in leaves]

    errors = gradcheck(lambda *a: forward(name, a)[0].numpy(), backward,
                       inputs(name, np.float64), rng=np.random.default_rng(17),
                       complex_op=name == "ce")
    print("MEASURE", json.dumps({name: errors}))


@pytest.mark.torch_ref
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", cases + ["extreme"])
def test_reference(name, dtype):
    torch = pytest.importorskip("torch")
    arrays = inputs(name, dtype)
    y, leaves = forward(name, arrays)
    x = torch.tensor(arrays[0], requires_grad=True)
    refs = [x]
    if name == "linear":
        layer = torch.nn.Linear(3, 2, dtype=x.dtype)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(arrays[1].T))
            layer.bias.copy_(torch.tensor(arrays[2]))
        ref = layer(x)
        refs.extend([layer.weight, layer.bias])
    elif name == "relu":
        ref = x.relu()
    elif name == "flatten":
        ref = x.flatten(1)
    elif name == "dropout":
        ref = x * torch.tensor(keep) / .75
    else:
        ref = torch.nn.functional.cross_entropy(x, torch.tensor(labels, dtype=torch.long))
    g = np.random.default_rng(5).standard_normal(y.shape).astype(dtype)
    y.backward(g)
    ref.backward(torch.tensor(g))
    tol = (1e-7, 1e-9) if dtype == np.float64 else (1e-4, 1e-5)
    assert y.dtype == dtype
    np.testing.assert_allclose(y.numpy(), ref.detach().numpy(), *tol)
    differences = []
    for p, other in zip(leaves, refs, strict=True):
        expected = other.grad.numpy()
        if name == "linear" and other is layer.weight:
            expected = expected.T
        assert p.grad.dtype == dtype and p.grad.shape == expected.shape
        np.testing.assert_allclose(p.grad, expected, *tol)
        differences.append(float(np.max(np.abs(p.grad-expected))))
    print("LAYER_RECORD", json.dumps(dict(case=name, dtype=dtype.__name__, gradients=differences)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extreme_loss(dtype):
    a = np.array([[1000, -1000, 0], [0, -50, 50], [0, 1, 0], [-1000]*3,
                  [1000, 1000, -1000], [50, -50, 0]], dtype=dtype)
    targets = np.array([1, 0, 1, 0, 1, 0])
    z = Tensor(a, True)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        loss = nn.CrossEntropyLoss()(z, targets)
        assert loss.shape == () and loss._ctx.parents == (z,)
        targets_copy = targets.copy()
        targets[:] = 2
        loss.backward()
    shifted = a.astype(np.float64) - a.max(axis=1, keepdims=True)
    logp = shifted - np.logaddexp.reduce(shifted, axis=1, keepdims=True)
    expected = -logp[np.arange(len(a)), targets_copy].mean()
    grad = (np.exp(logp) - np.eye(3)[targets_copy])/len(a)
    assert np.isfinite(loss.item()) and np.isfinite(z.grad).all()
    np.testing.assert_allclose(loss.item(), expected, rtol=1e-6)
    # Subnormal float32 probabilities may round by one representable step.
    floor = np.finfo(dtype).smallest_subnormal if dtype == np.float32 else 0
    np.testing.assert_allclose(z.grad, grad, rtol=1e-6, atol=floor)


@pytest.mark.parametrize("bad", [[-1, 0], [0, 3], [0.5, 1.], [[1], [1]], [1], Tensor([0, 1])])
def test_invalid_labels(bad):
    with pytest.raises((TypeError, ValueError)):
        nn.CrossEntropyLoss()(Tensor(np.ones((2, 3))), bad)


def test_dropout_streams():
    def sample():
        be.seed(81)
        a, b = nn.Dropout(.2), nn.Dropout(.2)
        x = Tensor(np.ones(100000, np.float32), True)
        first, second, third = a(x), a(x), b(x)
        first.sum().backward()
        np.testing.assert_array_equal(x.grad, first.numpy())
        assert abs(first.numpy().mean()-1) < .01
        assert not np.array_equal(first.data, second.data)
        assert not np.array_equal(first.data, third.data)
        assert a.eval()(x) is x and nn.Dropout(0)(x) is x
        return np.stack([t.numpy() for t in (first, second, third)])
    np.testing.assert_array_equal(sample(), sample())
    for p in [-.1, 1, np.nan]:
        with pytest.raises(ValueError):
            nn.Dropout(p)


def test_module_tree_and_snapshots():
    model = nn.Sequential(nn.Linear(3, 3), nn.Sequential(nn.ReLU(), nn.Dropout(.2)),
                          nn.Linear(3, 2, bias=False))
    assert list(dict(model.named_parameters())) == ["0.weight", "0.bias", "2.weight"]
    assert all(isinstance(p, nn.Parameter) and p.requires_grad for p in model.parameters())
    x = Tensor([[1, 2, 3]])
    model.eval()
    assert not model[1][1].training
    out = model(x)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())
    original = model.state_dict()
    changed = model.state_dict()
    changed["0.weight"][:] = 100
    assert not np.array_equal(changed["0.weight"], model[0].weight.data)
    with pytest.raises(ValueError):
        model.load_state_dict({**changed, "2.weight": np.zeros(2)})
    np.testing.assert_array_equal(model[0].weight.data, original["0.weight"])
    with pytest.raises(ValueError):
        model.load_state_dict({})
    model.load_state_dict(changed)
    model.load_state_dict(original)
    original["0.weight"][:] = -5
    np.testing.assert_array_equal(out.data, model(x).data)
    model.train()
    assert model[1][1].training
    model.extra = model[0]
    assert len(list(model.parameters())) == 3
    model.extra = nn.Parameter([2.])
    assert len(list(model.parameters())) == 4
    model.extra = None
    assert len(list(model.parameters())) == 3


def test_initialization():
    from avalanche.nn import init
    be.seed(0)
    w = nn.Linear(256, 256)
    assert not w.bias.numpy().any()
    assert w.weight.shape == (256, 256)
    assert w.weight.numpy().std() == pytest.approx(np.sqrt(2/256), rel=.02)
    assert not np.array_equal(w.weight.data, nn.Linear(256, 256).weight.data)
    be.seed(0)
    np.testing.assert_array_equal(w.weight.data, nn.Linear(256, 256).weight.data)
    z = nn.Linear(128, 256, init="xavier").weight.numpy()
    assert abs(z).max() <= np.sqrt(6/384)
    assert z.std() == pytest.approx(np.sqrt(2/384), rel=.02)
    assert init.normal((256, 128), std=.01).std() == pytest.approx(.01, rel=.02)


@pytest.mark.torch_ref
def test_whole_network():
    torch = pytest.importorskip("torch")
    for dtype in (np.float64, np.float32):
        errors = network_errors(torch, dtype)
        if dtype == np.float64:
            print("MEASURE", json.dumps({"network_max_abs": errors}))
        print("NETWORK_RECORD", json.dumps(dict(dtype=dtype.__name__, gradients=errors)))


def network_errors(torch, dtype):
    be.seed(0)
    previous = be.get_default_dtype()
    try:
        be.set_default_dtype(dtype)
        net = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Dropout(.2),
                            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(.2),
                            nn.Linear(256, 10, init="xavier")).eval()
    finally:
        be.set_default_dtype(previous)
    x = np.random.default_rng(31).normal(size=(8, 28, 28)).astype(dtype)
    targets = np.arange(8, dtype=np.int64)
    loss = nn.CrossEntropyLoss()(net(Tensor(x)), targets)
    loss.backward()
    z = torch.tensor(x).flatten(1)
    refs = []
    for i in (1, 4, 7):
        weight = torch.tensor(net[i].weight.numpy().T, requires_grad=True)
        bias = torch.tensor(net[i].bias.numpy(), requires_grad=True)
        refs.extend([weight, bias])
        z = torch.nn.functional.linear(z, weight, bias)
        if i != 7:
            z = torch.relu(z)
    torch.nn.functional.cross_entropy(z, torch.tensor(targets)).backward()
    errors = {}
    assert len(list(net.parameters())) == 6
    for (name, p), ref in zip(net.named_parameters(), refs, strict=True):
        expected = ref.grad.numpy().T
        assert p.grad.dtype == dtype and p.grad.shape == expected.shape
        assert np.count_nonzero(expected)
        if dtype == np.float64:
            np.testing.assert_allclose(p.grad, expected, rtol=1e-6, atol=1e-8)
        else:
            np.testing.assert_allclose(p.grad, expected, rtol=5e-4, atol=5e-5)
        errors[name] = float(np.abs(p.grad-expected).max())
    return errors


def test_replacing_registered_attributes_preserves_order():
    net = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    layer = nn.Linear(2, 3)
    setattr(net, "0", layer)
    assert net[0] is layer and net(Tensor([[1, 2]])).shape == (1, 1)
    layer.weight = nn.Parameter(np.zeros((2, 3)))
    assert list(layer.state_dict()) == ["weight", "bias"]
    del layer.bias
    assert list(layer.state_dict()) == ["weight"]


def test_dropout_exact_scale_and_seed():
    x = Tensor(np.ones(keep.shape), True)
    multiplier = keep.astype(np.float64) * (4/3)
    g = np.arange(6).reshape(2, 3) - 2
    out = nn.Dropout(.25, FixedMask(keep))(x)
    np.testing.assert_array_equal(out.data, multiplier)
    out.backward(g)
    np.testing.assert_array_equal(x.grad, g*multiplier)
