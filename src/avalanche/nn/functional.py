"""Stateless neural network maps."""

from avalanche import Function, Tensor, backend as be

relu = Tensor.relu
sigmoid = Tensor.sigmoid
tanh = Tensor.tanh
softmax = Tensor.softmax
log_softmax = Tensor.log_softmax


def dropout(x, p, training, rng):
    """Preserve shape S. The constant multiplier is also the local derivative."""
    if not 0 <= p < 1:
        raise ValueError("Expected 0 <= p < 1")
    if not training or p == 0:
        return x
    mask = (rng.random(x.shape) >= p).astype(x.dtype)
    return x * (mask / (1-p))


class _CrossEntropy(Function):
    """Mean negative log probability of one integer class per row of logits (N,C)."""

    @staticmethod
    def forward(ctx, z, *, labels):
        """Subtract a row maximum before evaluating log(sum(exp(z))) - z[target]."""
        if z.ndim != 2 or not z.size:
            raise ValueError("Expected nonempty (N,C) logits")
        n, classes = z.shape
        y = be.asarray(labels)
        if y.shape != (n,) or y.dtype.kind not in "iu":
            raise ValueError("Expected an integer label vector of length N")
        if (y < 0).any() or (y >= classes).any():
            raise ValueError("Class index out of range")
        row = be.xp.arange(n)
        shifted = z - z.max(axis=1, keepdims=True)
        exps = be.xp.exp(shifted)
        totals = exps.sum(axis=1, keepdims=True)
        if ctx.recording:
            # Save the local slope so subsequent edits to caller labels are harmless.
            exps /= totals
            exps[row, y] -= 1
            ctx.save(exps)
        return (be.xp.log(totals[:, 0]) - shifted[row, y]).mean()

    @staticmethod
    def backward(ctx, grad):
        """Map scalar G to G * (softmax - onehot)/N of shape (N,C)."""
        slope, = ctx.saved
        return (grad * slope / len(slope),)


def cross_entropy(logits, int_labels):
    """Fuse (N,C) logits to scalar loss with slope (softmax - onehot)/N."""
    if isinstance(int_labels, Tensor):
        raise TypeError("Labels must be integer arrays")
    return _CrossEntropy.apply(logits, labels=int_labels)
