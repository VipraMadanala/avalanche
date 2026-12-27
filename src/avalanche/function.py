"""Reverse-mode operation contexts and broadcast adjoints."""

# Isolate recording state across nested calls and independent execution contexts.
from contextlib import contextmanager
from contextvars import ContextVar

from avalanche import backend as be

# Record by default so the first differentiable operation links its inputs.
_enabled = ContextVar("grad_enabled", default=True)


def is_grad_enabled() -> bool:
    """Return the recording flag. This control operation has no array derivative."""
    # Consult the current execution context, even when callers nest scopes.
    return _enabled.get()


@contextmanager
def no_grad():
    """Temporarily suppress graph construction without changing input flags."""
    # A token remembers the enclosing state even on exceptional exits.
    token = _enabled.set(False)
    try:
        yield
    finally:
        # Restore the prior state instead of unconditionally enabling gradients.
        _enabled.reset(token)


def unbroadcast(grad, target_shape: tuple):
    """Adjoint of broadcasting S to T. Sum the copies in T back to shape S."""
    # New leading dimensions behave like implicit length-one axes.
    leading = grad.ndim - len(target_shape)
    aligned = (1,) * leading + tuple(target_shape)
    # Sum precisely the axes along which forward replicated each value.
    axes = tuple(i for i, (s, t) in enumerate(zip(aligned, grad.shape))
                 if s == 1 and t != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    # Drop only the implicit axes, preserving original length-one dimensions.
    return grad.reshape(target_shape)


class Function:
    """One invocation of Y = f(X1,...,Xn). Backward returns J_i.T @ G in each Xi shape."""

    def save(self, *arrays) -> None:
        """Retain forward values with original shapes for the local derivative."""
        # Avoid retaining large activations during inference.
        if self.recording:
            self.saved = arrays

    @staticmethod
    def forward(ctx, *arrays, **kw):
        """Compute one array Y = f(*arrays) and save values needed by backward."""
        # Each concrete operation defines its own array map.
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad) -> tuple:
        """Map G shaped like Y to one J_i.T @ G per input, or None for constants."""
        # Never supply an implicit identity derivative for an unfinished operation.
        raise NotImplementedError

    @classmethod
    def apply(cls, *tensors, **kw):
        """Run f on tensor storage and attach its local derivative only when needed."""
        # Delay this import to break the Tensor and operation definition cycle.
        from avalanche.tensor import Tensor
        # Each invocation owns its saved state, including repeated uses of one class.
        ctx = cls()
        ctx.recording = is_grad_enabled() and any(x.requires_grad for x in tensors)
        # Keep parent order and multiplicity so x*x receives two contributions.
        ctx.parents = tensors
        ctx.saved = ()
        if ctx.recording:
            ctx.versions = tuple(x._version for x in tensors)
        arrays = tuple(x._data for x in tensors)
        value = be.asarray(cls.forward(ctx, *arrays, **kw))
        # A custom identity operation can return a leaf array directly.
        if not ctx.recording and any(value is a for a in arrays):
            value = value.copy()
        # Only tracked outputs retain their producer and its inputs.
        return Tensor._result(value, ctx if ctx.recording else None)
