"""Compare each vector-Jacobian product with differences and a separate engine."""
from dataclasses import dataclass
import json
from typing import Callable

import numpy as np
import pytest

from avalanche import Tensor, backend as be, concatenate, no_grad
from avalanche.utils.gradcheck import gradcheck


@dataclass(frozen=True)
class Case:
    name: str
    shapes: tuple
    op: Callable
    reference: Callable | None = None
    domain: str = "signed"
    complex_op: bool = False
    batched: bool = False


def diamond(x):
    z = x*x
    return (z+z)*(z+1)


CASES = [
    Case("add", ((3, 1), (1, 4)), lambda x, y: x + y),
    Case("add_leading", ((5,), (2, 5)), lambda x, y: x + y),
    Case("add_scalar", ((), (2, 3)), lambda x, y: x + y),
    Case("radd", ((2, 3),), lambda x: 0.75 + x),
    Case("mul", ((1, 3, 1, 4), (2, 1, 5, 4)), lambda x, y: x * y),
    Case("rmul", ((2, 3),), lambda x: 1.25 * x),
    Case("sum", ((2, 3),), lambda x: x.sum()),
    Case("sum_axes", ((2, 3, 4),), lambda x: x.sum(axis=(0, -1), keepdims=True),
         lambda t, x: x.sum(dim=(0, -1), keepdim=True)),
    Case("shared", ((3, 2),), lambda x: x*x + x, complex_op=True),
    Case("sub", ((2, 1), (3,)), lambda x, y: x-y),
    Case("rsub", ((2, 3),), lambda x: 2-x),
    Case("neg", ((2, 3),), lambda x: -x),
    Case("div", ((2, 1), (3,)), lambda x, y: x/y),
    Case("rdiv", ((2, 3),), lambda x: 0.75/x),
    Case("pow", ((2, 1), (3,)), lambda x, y: x**y, domain="positive"),
    Case("pow_int", ((2, 3),), lambda x: x**3),
    Case("rpow", ((2, 3),), lambda x: 1.75**x),
    Case("exp", ((2, 3),), lambda x: x.exp()),
    Case("log", ((2, 3),), lambda x: x.log(), domain="positive"),
    Case("sqrt", ((2, 3),), lambda x: x.sqrt(), domain="positive"),
    Case("abs", ((2, 3),), lambda x: abs(x)),
    Case("mean", ((2, 3),), lambda x: x.mean()),
    Case("mean_axes", ((2, 3, 4),), lambda x: x.mean(axis=(0, -1)),
         lambda t, x: x.mean(dim=(0, -1))),
    Case("max", ((2, 3),), lambda x: x.max(), domain="spaced", complex_op=True),
    Case("max_axes", ((2, 3, 4),), lambda x: x.max(axis=(-1, 0), keepdims=True),
         lambda t, x: t.amax(x, dim=(-1, 0), keepdim=True), "spaced", True),
    Case("max_axis", ((3, 4),), lambda x: x.max(axis=-1),
         lambda t, x: x.max(dim=-1).values, "spaced", True),
    Case("var", ((2, 3),), lambda x: x.var(),
         lambda t, x: x.var(correction=0), complex_op=True),
    Case("var_axes", ((2, 3, 4),), lambda x: x.var(axis=(0, -1), keepdims=True),
         lambda t, x: x.var(dim=(0, -1), correction=0, keepdim=True), complex_op=True),
    Case("reshape", ((2, 3, 4),), lambda x: x.reshape(4, -1)),
    Case("transpose", ((2, 3, 4),), lambda x: x.transpose(1, -1, 0),
         lambda t, x: x.permute(1, -1, 0)),
    Case("T", ((2, 3),), lambda x: x.T),
    Case("flatten", ((2, 3, 4),), lambda x: x.flatten()),
    Case("getitem", ((4, 3),), lambda x: x[[2, 0, 2], 1:]),
    Case("slice", ((3, 4),), lambda x: x[1:, None, ::2]),
    Case("scalar_index", ((3, 4),), lambda x: x[1, -1]),
    Case("concatenate", ((2, 1), (2, 3), (2, 2)), lambda *xs: concatenate(xs, axis=-1),
         lambda t, *xs: t.cat(xs, dim=-1)),
    Case("large_directional", ((15, 16),), lambda x: x.reshape(20, 12).T),
    Case("matmul", ((3, 4), (4, 2)), lambda x, y: x @ y),
    Case("matmul_transposed", ((4, 3), (4, 2)), lambda x, y: x.T @ y),
    Case("matmul_shared", ((2, 3, 4), (4, 5)), lambda x, y: x @ y, batched=True),
    Case("matmul_batched", ((2, 3, 4), (2, 4, 5)), lambda x, y: x @ y, batched=True),
    Case("matmul_broadcast", ((2, 1, 3, 4), (1, 3, 4, 2)), lambda x, y: x @ y, batched=True),
    Case("matmul_left", ((3, 4), (2, 4, 5)), lambda x, y: x @ y, batched=True),
    Case("relu", ((3, 4),), lambda x: x.relu()),
    Case("sigmoid", ((3, 4),), lambda x: x.sigmoid()),
    Case("tanh", ((3, 4),), lambda x: x.tanh()),
    Case("softmax", ((3, 4),), lambda x: x.softmax(-1), complex_op=True),
    Case("softmax_axis", ((2, 3, 4),), lambda x: x.softmax(1), complex_op=True),
    Case("log_softmax", ((3, 4),), lambda x: x.log_softmax(-1), complex_op=True),
    Case("log_softmax_axis", ((2, 3, 4),), lambda x: x.log_softmax(0), complex_op=True),
    Case("composite", ((3, 4), (4, 5), (5,)), lambda a, b, c: ((a@b).relu()*c).mean(),
         domain="composite", complex_op=True),
    Case("rmatmul", ((2, 3),), lambda x: np.array([[1., -2.]], dtype=x.dtype) @ x,
         lambda t, x: t.tensor([[1., -2.]], dtype=x.dtype) @ x),
    Case("scaled_offset", ((2, 3),), lambda x: x + 0.5),
    Case("diamond", ((3, 4),), diamond, complex_op=True),
    Case("matrix_chain", ((2, 3), (3, 4), (4, 2)), lambda a, b, c: (a@b)@c, complex_op=True),
]


def inputs(case, rng, dtype):
    if case.domain == "composite":
        # Require active and inactive units, well clear of the ReLU kink.
        while True:
            a, b, c = [rng.uniform(-1, 1, shape).astype(dtype) for shape in case.shapes]
            z = a @ b
            if np.min(np.abs(z)) > 0.02 and z.min() < 0 < z.max():
                return a, b, c
    xs = []
    for shape in case.shapes:
        a = rng.uniform(0.4, 1.4, size=shape)
        if case.domain == "signed":
            a *= rng.choice([-1, 1], size=shape)
        elif case.domain == "spaced":
            grid = (np.arange(a.size) - (a.size - 1) / 2) * 0.1
            a = rng.permutation(grid).reshape(shape) + rng.uniform(-0.0005, 0.0005, shape)
        xs.append(np.asarray(a, dtype=dtype))
    return tuple(xs)


def tensors(xs):
    return [Tensor(a, requires_grad=True, dtype=a.dtype) for a in xs]


def evaluate(case, xs, upstream):
    args = tensors(xs)
    out = case.op(*args)
    assert out.dtype == xs[0].dtype and out.requires_grad
    out.backward(upstream)
    for a in args:
        assert a.grad.shape == a.shape and a.grad.dtype == a.dtype
    return out.numpy(), tuple(be.to_numpy(a.grad) for a in args)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_numerical(backend, case, seed):
    rng = np.random.default_rng(seed)
    xs = inputs(case, rng, np.float64)

    def forward(*arrays):
        with no_grad():
            return case.op(*tensors(arrays)).numpy()

    def backward(r, *arrays):
        return evaluate(case, arrays, r)[1]

    errors = gradcheck(forward, backward, xs, rng=rng, complex_op=case.complex_op)
    assert len(errors) == len(xs)
    print("C1_RECORD", json.dumps(dict(case=case.name, seed=seed, errors=errors)))


@pytest.mark.torch_ref
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference(backend, case, dtype, seed):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(seed)
    xs = inputs(case, rng, dtype)
    args = [torch.tensor(a, requires_grad=True) for a in xs]
    out = case.reference(torch, *args) if case.reference else case.op(*args)
    r = np.asarray(rng.standard_normal(tuple(out.shape)), dtype=dtype)
    ref = torch.autograd.grad((out * torch.tensor(r)).sum(), args)
    value, grads = evaluate(case, xs, r)
    complex_ref = case.complex_op or case.batched
    if dtype == np.float64:
        limits = (1e-6, 1e-8) if complex_ref else (1e-7, 1e-9)
    else:
        limits = (5e-4, 5e-5) if complex_ref else (1e-4, 1e-5)
    differences = []
    for actual, expected in zip((value, *grads), (out, *ref), strict=True):
        expected = expected.detach().numpy()
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, rtol=limits[0], atol=limits[1])
        differences.append(float(np.max(np.abs(actual - expected))))
    print("C1_RECORD", json.dumps(dict(case=case.name, seed=seed, dtype=dtype.__name__,
                                       max_abs=differences)))
