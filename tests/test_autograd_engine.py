import numpy as np
import pytest

from avalanche import Tensor, Function, backend as be, no_grad, is_grad_enabled
from avalanche.function import unbroadcast


def test_basics():
    x = Tensor([[2, 3]])
    assert (x.shape, x.size, x.ndim, x.dtype) == ((1, 2), 2, 2, np.float32)
    assert x.grad is None and not x.requires_grad
    assert (x+x)._ctx is None
    assert Tensor(7).item() == 7
    assert Tensor(1, dtype=np.float64).dtype == np.float64
    with pytest.raises(TypeError):
        Tensor([1], requires_grad=True, dtype=np.int64)


def test_graph_and_seed(backend):
    x = Tensor([1., 2.], True)
    c = Tensor([2., 3.])
    y = x*c
    assert y._ctx.parents == (x, c)
    with pytest.raises(ValueError, match="scalar"):
        y.backward()
    with pytest.raises(ValueError, match="shape"):
        y.backward([1])
    y.backward([3, -4])
    np.testing.assert_array_equal(be.to_numpy(x.grad), [6, -12])
    assert c.grad is None
    with pytest.raises(ValueError):
        y.detach().backward([1, 1])


def test_diamond_and_repeated_backward(backend):
    x = Tensor(2., True)
    z = x*x
    z.retain_grad()
    # (z+z)*(z+1) = 2z^2 + 2z. At x=2, dL/dx=(4z+2)*2x=72.
    y = (z+z)*(z+1)
    y.backward()
    assert y.item() == 40 and x.grad.item() == 72
    y.backward()
    assert x.grad.item() == 144 and z.grad.item() == 36
    x.zero_grad()
    assert x.grad is None
    y.backward(0.5)
    assert x.grad.item() == 36


def test_three_edges_and_frozen_branch():
    x = Tensor(3, True)
    (x*x+x).backward()
    assert x.grad.item() == 7
    x.zero_grad()
    (x*x.detach()).backward()
    assert x.grad.item() == 3


def test_iterative_chain():
    x = Tensor(1., True)
    y = x
    for _ in range(1000):
        y = y + 1
    y.backward()
    assert y.item() == 1001 and x.grad.item() == 1


def test_nested_grad_mode():
    x = Tensor(1, True)
    with pytest.raises(RuntimeError):
        with no_grad():
            with no_grad():
                assert not is_grad_enabled()
            y = x*x
            assert not y.requires_grad and y._ctx is None
            raise RuntimeError("restore")
    assert is_grad_enabled() and (x+x)._ctx is not None


def test_no_mutation():
    a = np.array([2.0], dtype=np.float32)
    x = Tensor(a, True)
    y = x*x
    a[0] = 7
    x.numpy()[0] = 8
    with pytest.raises(ValueError):
        x.data[0] = 9
    with pytest.raises(ValueError):
        y.data[0] = 8
    y.backward([1])
    np.testing.assert_array_equal(x.grad, [4])


def test_unbroadcast():
    a = np.arange(24.).reshape(2, 3, 4)
    np.testing.assert_array_equal(unbroadcast(a, (3, 1)), [[60], [92], [124]])
    np.testing.assert_array_equal(unbroadcast(a, ()), 276)


def test_custom_function():
    class Scale(Function):
        @staticmethod
        def forward(ctx, x, *, factor):
            ctx.save(factor)
            return x * factor

        @staticmethod
        def backward(ctx, grad):
            factor, = ctx.saved
            return (grad * factor,)

    x = Tensor(2., True)
    Scale.apply(x, factor=3).backward()
    assert x.grad.item() == 3


def test_offset_limitation():
    # Both probes round to the same output. Use a centered function for differences.
    x = np.float64(0)
    assert (1e20 + (x+1e-6)) == (1e20 + (x-1e-6))
    a = Tensor(x, True, dtype=np.float64)
    (a + 1e20).backward()
    assert a.grad.item() == 1


def test_zero_powers_and_absolute_subgradient():
    x = Tensor([-2., 0., 3.], True)
    with np.errstate(all="raise"):
        (x**0 + x**2 + abs(x)).sum().backward()
    np.testing.assert_array_equal(x.grad, [-5., 0., 7.])


def test_bad_custom_derivative():
    class Bad(Function):
        @staticmethod
        def forward(ctx, x):
            return x.copy()

        @staticmethod
        def backward(ctx, grad):
            return (grad, grad)

    with pytest.raises(ValueError, match="one gradient"):
        Bad.apply(Tensor(1, True)).backward()


def test_first_max_in_c_order(backend):
    x = Tensor([[[1, 5], [7, 7]], [[5, 0], [7, 1]]], True)
    x.max(axis=(2, 0)).backward([3, -2])
    np.testing.assert_array_equal(be.to_numpy(x.grad), [[[0, 3], [-2, 0]], [[0, 0], [0, 0]]])
    x.zero_grad()
    x.max().backward()
    np.testing.assert_array_equal(be.to_numpy(x.grad), [[[0, 0], [1, 0]], [[0, 0], [0, 0]]])


@pytest.mark.parametrize("method", ["sum", "mean", "max", "var"])
def test_axis_contract(method):
    x = Tensor([[1, 2], [3, 4]], True)
    op = getattr(x, method)
    for axis in ((1, -1), 2, -3):
        with pytest.raises(ValueError):
            op(axis=axis)
    out = op(axis=(), keepdims=True)
    np.testing.assert_array_equal(out.numpy(), np.zeros_like(x.data) if method == "var" else x.numpy())
    out.backward(np.ones(x.shape))
    np.testing.assert_array_equal(x.grad, np.zeros_like(x.data) if method == "var" else np.ones_like(x.data))


def test_population_variance_and_mean():
    x = Tensor([1, 3], True)
    v = x.var()
    assert v.item() == 1
    v.backward()
    np.testing.assert_array_equal(x.grad, [-1, 1])
    x.zero_grad()
    x.mean(keepdims=True).backward([2])
    np.testing.assert_array_equal(x.grad, [1, 1])


def test_index_snapshot_and_overlap():
    x = Tensor([2., 4., 6.], True)
    idx = np.array([2, 0, 2])
    y = x[idx]
    idx[:] = 1
    y.backward([1, -3, 5])
    np.testing.assert_array_equal(x.grad, [-3, 0, 6])


def test_reversed_slice_and_mask():
    x = Tensor([2., 4., 6.], True)
    x[::-1][np.array([True, False, True])].backward([2, 7])
    np.testing.assert_array_equal(x.grad, [7, 0, 2])


def test_concat_repeated_and_empty():
    from avalanche import concatenate
    x = Tensor([1., 2.], True)
    y = Tensor([], True)
    concatenate([x, y, x]).backward([2, 3, 5, 7])
    np.testing.assert_array_equal(x.grad, [7, 10])
    assert y.grad.shape == (0,)


def test_shape_round_trip_and_scalar():
    x = Tensor(np.arange(24.).reshape(2, 3, 4), True)
    y = x.transpose((2, 0, 1)).reshape((4, 6))
    y.backward(np.arange(24.).reshape(4, 6))
    np.testing.assert_array_equal(x.grad, np.arange(24.).reshape(4, 2, 3).transpose(1, 2, 0))
    assert Tensor([3.]).reshape(()).shape == ()
    assert x.T.shape == (4, 3, 2)


def test_matmul_hand_example():
    a = Tensor([[1, 2]], True)
    b = Tensor([[3], [4]], True)
    y = a @ b
    assert y.item() == 11
    y.backward([[2]])
    np.testing.assert_array_equal(a.grad, [[6, 8]])
    np.testing.assert_array_equal(b.grad, [[2], [4]])


def test_reflected_matmul():
    b = Tensor([[2], [3]], True)
    y = np.array([[4, 5]], dtype=np.float32) @ b
    y.backward([[1]])
    np.testing.assert_array_equal(b.grad, [[4], [5]])


def test_matmul_rank_and_inner_dimension():
    with pytest.raises(ValueError):
        Tensor([1., 2.]) @ Tensor([[2.], [3.]])
    with pytest.raises(ValueError):
        Tensor([[1., 2.]]) @ Tensor([[3.]])


def test_relu_at_zero():
    x = Tensor([-2, 0, 1], True)
    x.relu().backward([1, 2, 3])
    np.testing.assert_array_equal(x.grad, [0, 0, 3])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stable_activations(dtype):
    x = Tensor([[-1000, 0, 1000], [1000, 1000, 1000]], True, dtype=dtype)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        p, logp, s = x.softmax(), x.log_softmax(), x.sigmoid()
        np.testing.assert_allclose(p.numpy(), [[0, 0, 1], [1/3]*3], rtol=1e-7)
        np.testing.assert_allclose(logp.numpy(), [[-2000, -1000, 0], [-np.log(3)]*3], rtol=1e-7)
        np.testing.assert_array_equal(s.numpy()[0], [0, 0.5, 1])
        logp.backward([[1, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(x.grad[0], [1, 0, -1])


def test_softmax_conserves_probability():
    x = Tensor([[0., 0.]], True, dtype=np.float64)
    x.softmax().backward([[1, 3]])
    np.testing.assert_allclose(x.grad, [[-0.5, 0.5]], rtol=1e-12)


def test_dot_shared_edges_and_shapes():
    x = Tensor([[1, 2, 3]], True)
    y = (x*x + x).sum()
    dot = y.to_dot()
    assert dot.startswith("digraph") and dot.rstrip().endswith("}")
    assert all(name in dot for name in ("Mul", "Add", "Sum", "(1, 3)", "float32"))
    assert dot.count(" -> ") == 8  # Five input edges and three output edges.
    assert dot.count("t0 -> ") == 3
    assert dot == y.to_dot() and x.grad is None
    assert " -> " not in y.detach().to_dot()


def test_dot_deep_graph():
    y = Tensor(1, True)
    for _ in range(1000):
        y = y + 1
    assert y.to_dot().count(" -> ") == 3000


def test_leaf_alias_before_graph():
    x = Tensor([3., 4.], True)
    with pytest.raises(ValueError):
        x.data[:][0] = 2
    old = x.numpy()
    old[0] = 2
    with no_grad():
        x.assign(old)
    y = (x*x).sum()
    old[0] = 9
    y.backward()
    np.testing.assert_array_equal(x.grad, [4, 8])


def test_no_grad_view_cannot_edit_saved_values():
    x = Tensor([3., 4.], True)
    y = (x*x).sum()
    with no_grad():
        view = x.reshape(2, 1)
        view.assign([[-7], [4]])
    assert view.data[0, 0] == -7
    y.backward()
    np.testing.assert_array_equal(x.grad, [6, 8])


def test_seed_alias_and_scalar_storage():
    x = Tensor(3., True)
    y = x*x
    y.retain_grad()
    y.backward()
    assert isinstance(x.grad, np.ndarray) and x.grad.shape == ()
    y.backward(y.grad)
    assert y.grad.item() == 2 and x.grad.item() == 12


def test_reuse_gradient_as_seed():
    x = Tensor([3.], True)
    y = 2*x
    y.retain_grad()
    y.backward([3.])
    y.backward(y.grad)
    np.testing.assert_array_equal(x.grad, [12.])


def test_mixed_dtype_gradients_follow_parents():
    x = Tensor([1., 2.], True, dtype=np.float32)
    y = Tensor(2., True, dtype=np.float64)
    (x*y).sum().backward()
    assert x.grad.dtype == np.float32 and y.grad.dtype == np.float64
    assert y.grad.item() == 3


def test_broadcast_empty_and_singleton():
    x = Tensor(np.empty((0, 3)), True)
    y = Tensor(np.ones((1, 3)), True)
    (x+y).sum().backward()
    assert x.grad.shape == (0, 3)
    np.testing.assert_array_equal(y.grad, [[0, 0, 0]])


def test_gradient_shape_contract_for_custom_function():
    class BadShape(Function):
        @staticmethod
        def forward(ctx, x):
            return x.sum()

        @staticmethod
        def backward(ctx, grad):
            return (grad,)

    with pytest.raises(ValueError, match="shape"):
        BadShape.apply(Tensor([1., 2.], True)).backward()
