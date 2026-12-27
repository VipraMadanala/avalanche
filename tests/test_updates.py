import numpy as np
import pytest

from avalanche import Tensor, no_grad


def test_live_loss_update():
    p = Tensor([2.], True)
    loss = (p*p).sum()
    loss.backward()
    np.testing.assert_array_equal(p.grad, [4])
    with no_grad():
        p.assign(p.data - 0.1*p.grad)
    assert p.item() == pytest.approx(1.6)
    assert (p*p).sum().item() == pytest.approx(2.56)
    with pytest.raises(RuntimeError, match="stale"):
        loss.backward()
    np.testing.assert_array_equal(p.grad, [4])


def test_assignment_contract():
    x = Tensor([2.], True)
    y = x*x
    with pytest.raises(RuntimeError, match="no_grad"):
        x.assign([1])
    with no_grad():
        with pytest.raises(ValueError, match="shape"):
            x.assign(3)
        with pytest.raises(RuntimeError, match="leaf"):
            y.assign([2])
    for a in [x.data, y.data, x[:].data]:
        with pytest.raises(ValueError):
            a[0] = 0
    storage = x._data
    with no_grad():
        for i in range(100):
            x.assign(np.array([i], dtype=np.float64))
            assert x._data is storage and x.dtype == np.float32
    assert x.item() == 99


@pytest.mark.parametrize("frozen", [False, True])
def test_version_check_is_atomic(frozen):
    x = Tensor([[2., 3.]], not frozen)
    a = Tensor([1., 2.], True)
    losses = [(x*a).sum(), (x*a).sum() + (a*a).sum()]
    view_loss = (x.T[:, 0]*a).sum()
    with no_grad():
        x.assign([[4., 5.]])
    for loss in losses:
        with pytest.raises(RuntimeError, match="stale"):
            loss.backward()
        assert x.grad is a.grad is loss.grad is None
    if frozen:
        # A nonrecorded view owns a snapshot of its input.
        view_loss.backward()
        np.testing.assert_array_equal(a.grad, [2., 3.])
    else:
        with pytest.raises(RuntimeError, match="stale"):
            view_loss.backward()
        assert x.grad is a.grad is None


def test_leaf_only_and_retention():
    x = Tensor(3., True)
    z = x*x
    loss = z+z
    loss.backward()
    assert z.grad is loss.grad is None and x.grad.item() == 12
    z.retain_grad()
    loss.backward()
    assert x.grad.item() == 24 and z.grad.item() == 2


def test_display_and_length():
    x = Tensor([[1., 2.]], True)
    assert len(x) == 1
    assert all(word in repr(x) for word in ("Tensor", "float32", "(1, 2)", "requires_grad=True"))
    with pytest.raises(TypeError):
        len(Tensor(3.))


def test_numpy_dispatch():
    x = Tensor([[2.]], True)
    y = np.float32(2)*x + np.array([[3.]])@x + 5-x + 8/x + 2**x
    assert y.dtype == np.float32 and y.item() == 21
    y.backward([[1.]])
    np.testing.assert_allclose(x.grad, [[2+3-1-2+4*np.log(2)]], rtol=1e-6)
    assert not any(hasattr(Tensor, f"__i{op}__") for op in
                   ("add", "sub", "mul", "truediv", "pow", "matmul"))
