"""Host-side checks for derivatives of real-valued array functions."""

from avalanche import backend as be


def _probes(x, rng):
    # Small inputs get every coordinate, including the scalar case.
    if x.size <= 200:
        for index in be.np.ndindex(x.shape):
            # Use a basis vector so the directional derivative is one entry.
            v = be.np.zeros_like(x)
            v[index] = 1
            yield v
    else:
        # Five unit vectors keep the perturbation length independent of size.
        for _ in range(5):
            v = rng.standard_normal(x.shape)
            yield v / be.np.linalg.norm(v)


def gradcheck(forward, backward, inputs, *, rng, complex_op: bool = False) -> list[tuple[float, float]]:
    """Compare backward(R, *inputs) against differences of L = sum(forward(*inputs) * R).

    Forward must return a nonempty float64 result. R has the output shape.
    Backward returns one J_i.T @ R per floating input
    with that input's shape. Close over fixed integer labels in the callbacks.
    Return (relative L2, maximum absolute error) for each input or raise.
    """
    # Reject labels instead of treating class indices as continuous variables.
    if not inputs or any(be.np.asarray(x).dtype.kind != "f" for x in inputs):
        raise TypeError("Pass only floating-point inputs to gradcheck")
    # Copy to protect caller storage and keep small perturbations representable.
    xs = [be.np.array(x, dtype=be.np.float64) for x in inputs]
    eps = 1e-6
    # Empty arrays have no coordinates to check. Invalid inputs have no local derivative.
    for x in xs:
        if not x.size or not be.np.isfinite(x).all():
            raise ValueError("Expected nonempty finite inputs")
        # One evaluation must not change the next evaluation's base point.
        x.flags.writeable = False

    def evaluate(args):
        # Casting after an imprecise forward cannot recover a lost perturbation.
        out = be.np.asarray(forward(*args))
        if out.dtype != be.np.float64:
            raise TypeError("Expected a float64 forward result")
        # Require a meaningful output at the center and at both probe endpoints.
        if not out.size or not be.np.isfinite(out).all():
            raise AssertionError("Expected a nonempty finite forward result")
        return out

    # Hold one upstream gradient fixed across all inputs and both signs.
    shape = evaluate(xs).shape
    r = rng.standard_normal(shape)
    # A faulty backward must never overwrite the numerical reference.
    grads = backward(r.copy(), *(x.copy() for x in xs))
    if len(grads) != len(xs):
        raise AssertionError("Expected one gradient per input")

    def loss(i, value):
        # Replace just the input under examination, leaving all others fixed.
        args = xs.copy()
        args[i] = value
        # Prevent broadcasting from hiding a change in output shape.
        out = evaluate(args)
        if out.shape != shape:
            raise AssertionError("Output shape changed under perturbation")
        # Reduce to the scalar whose derivative the callback computes.
        return be.np.sum(out * r)

    # Both limits apply to each input so large gradients cannot mask small ones.
    limits = (1e-6, 1e-5) if complex_op else (1e-7, 1e-6)
    errors = []
    for i, (x, grad) in enumerate(zip(xs, grads)):
        # Reject accidental broadcasting and invalid derivatives before projection.
        g = be.np.asarray(grad, dtype=be.np.float64)
        if g.shape != x.shape or not be.np.isfinite(g).all():
            raise AssertionError(f"Invalid gradient for input {i}")
        # Project both derivative estimates onto exactly the same directions.
        analytic, numeric = [], []
        for v in _probes(x, rng):
            analytic.append(be.np.sum(g * v))
            # At large magnitudes rounding can erase the step and fake a zero slope.
            plus, minus = x + eps*v, x - eps*v
            if be.np.any((v != 0) & ((plus == x) | (minus == x))):
                raise ValueError(f"Perturbation lost to rounding for input {i}")
            # Subtract symmetric evaluations to cancel the second-order term.
            numeric.append((loss(i, plus) - loss(i, minus)) / (2*eps))
        # Bound the denominator when both estimates are nearly zero.
        norm = be.np.linalg.norm
        diff = be.np.asarray(analytic) - numeric
        relative = norm(diff) / max(norm(analytic) + norm(numeric), 1e-12)
        absolute = be.np.max(be.np.abs(diff), initial=0.0)
        # Positive comparisons also reject NaN errors.
        if not (relative <= limits[0] and absolute <= limits[1]):
            raise AssertionError(f"input {i}: relative={relative}, max_abs={absolute}, limits={limits}")
        # Keep diagnostics available even for a passing check.
        errors.append((relative, absolute))
    return errors
