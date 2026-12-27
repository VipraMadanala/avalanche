import numpy as np
import pytest

from avalanche.utils.gradcheck import gradcheck


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("func, derivative", [(np.square, lambda x: 2*x), (np.sin, np.cos)])
def test_known_gradients(seed, func, derivative):
    x = np.linspace(-1, 1, 12, dtype=np.float32).reshape(3, 4)
    expected = np.random.default_rng(seed).standard_normal(x.shape)

    def backward(r, a):
        assert a.dtype == np.float64
        np.testing.assert_array_equal(r, expected)
        return (r * derivative(a),)

    (errors,) = gradcheck(func, backward, (x,), rng=np.random.default_rng(seed))
    print(func.__name__, seed, errors)
    assert errors[0] <= 1e-7 and errors[1] <= 1e-6


@pytest.mark.parametrize("size, probes", [(200, 200), (201, 5)])
def test_probe_boundary_and_scalar_input(size, probes):
    calls = []
    x = np.linspace(-0.5, 0.5, size)

    def forward(a, b):
        calls.append(np.linalg.norm(a - x))
        return a * b

    results = gradcheck(forward, lambda r, a, b: (r*b, (r*a).sum()),
                        (x, np.array(0.25)), rng=np.random.default_rng(7))
    assert len(results) == 2
    assert len(calls) == 1 + 2 * (probes + 1)
    np.testing.assert_allclose(calls[1:1+2*probes], 1e-6, rtol=1e-8)


@pytest.mark.parametrize("size", [3, 201])
def test_reject_wrong_gradient(size):
    with pytest.raises(AssertionError, match="input 0"):
        gradcheck(np.square, lambda r, x: (r*x,), (np.ones(size),),
                  rng=np.random.default_rng(2))


def test_limits_are_independent():
    for scale, error in [(1e-5, 1e-8), (1000, 2e-6)]:
        def backward(r, x):
            return (r*scale + error,)
        with pytest.raises(AssertionError):
            gradcheck(lambda x: x*scale, backward, (np.zeros(1),),
                      rng=np.random.default_rng(0))

    def almost(r, x):
        return (r + 2e-7,)
    gradcheck(np.negative, lambda r, x: almost(-r, x), (np.zeros(1),),
              rng=np.random.default_rng(3), complex_op=True)


@pytest.mark.parametrize("bad", [(), (np.zeros(1),), (np.full(2, np.nan),)])
def test_reject_malformed_backward(bad):
    with pytest.raises(AssertionError):
        gradcheck(np.sin, lambda r, x: bad, (np.ones(2),), rng=np.random.default_rng(1))


def test_reject_nonfinite_base_point():
    def singular(x):
        return np.where(x == 0, np.nan, x)
    with pytest.raises(AssertionError, match="finite"):
        gradcheck(singular, lambda r, x: (r,), (np.zeros(1),), rng=np.random.default_rng(1))


def test_backward_cannot_erase_numerical_reference():
    def broken(r, x):
        r.fill(0)
        return (r,)
    with pytest.raises(AssertionError, match="input 0"):
        gradcheck(np.sin, broken, (np.zeros(2),), rng=np.random.default_rng(1))


def test_labels_are_fixed():
    with pytest.raises(TypeError):
        gradcheck(np.square, lambda r, x: (2*x*r,), (np.arange(4),),
                  rng=np.random.default_rng(1))


@pytest.mark.parametrize("x", [np.empty(0), np.array([1e20]), np.array([np.inf])])
def test_reject_vacuous_probes(x):
    # An empty domain or a lost perturbation must never certify a zero gradient.
    with pytest.raises(ValueError):
        gradcheck(lambda a: a, lambda r, a: (np.zeros_like(a),), (x,),
                  rng=np.random.default_rng(0))


def test_mixed_outputs_require_transposed_jacobian():
    def forward(x):
        return np.array([2*x[0] + 3*x[1], -x[0] + 4*x[1]])

    def correct(r, x):
        return (np.array([2*r[0] - r[1], 3*r[0] + 4*r[1]]),)

    x = (np.array([1., -2.]),)
    gradcheck(forward, correct, x, rng=np.random.default_rng(0))
    with pytest.raises(AssertionError, match="input 0"):
        gradcheck(forward, lambda r, a: (forward(r),), x, rng=np.random.default_rng(0))


def test_complex_tolerance_has_a_distinct_boundary():
    def backward(r, x):
        return (100*r + 2e-6,)

    args = (lambda x: 100*x, backward, (np.zeros(1),))
    gradcheck(*args, rng=np.random.default_rng(3), complex_op=True)
    with pytest.raises(AssertionError, match="input 0"):
        gradcheck(*args, rng=np.random.default_rng(3), complex_op=False)


def test_no_silent_loss_of_precision():
    # At x=1 the step is lost if the callback truncates to half precision.
    with pytest.raises(TypeError):
        gradcheck(lambda a: a.astype(np.float16), lambda r, a: (a*0,),
                  (np.ones(1),), rng=np.random.default_rng(1))
