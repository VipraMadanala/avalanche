"""Pointwise and normalized activations."""

# Resolve elementary functions on the active array module.
from avalanche import backend as be
from avalanche.function import Function


class ReLU(Function):
    """Shape-preserving Y = max(0,X). Backward returns G*(X>0)."""

    @staticmethod
    def forward(ctx, x):
        """Compute max(0,X) in X's shape and retain the local slope information."""
        # The strict comparison chooses slope zero at the kink.
        y = be.xp.maximum(x, 0)
        ctx.save(x > 0)
        return y

    @staticmethod
    def backward(ctx, grad):
        """Return G*(X>0) in the original input shape."""
        value, = ctx.saved
        return (grad * value,)


class Sigmoid(Function):
    """Shape-preserving Y = 1/(1+exp(-X)). Backward returns G*Y*(1-Y)."""

    @staticmethod
    def forward(ctx, x):
        """Compute 1/(1+exp(-X)) in X's shape and retain the local slope information."""
        # Use a nonpositive exponent on either side of zero to avoid overflow.
        t = be.xp.exp(-be.xp.abs(x))
        y = be.xp.where(x >= 0, 1, t) / (1 + t)
        ctx.save(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        """Return G*Y*(1-Y) in the original input shape."""
        value, = ctx.saved
        return (grad * value * (1 - value),)


class Tanh(Function):
    """Shape-preserving Y = tanh(X). Backward returns G*(1-Y^2)."""

    @staticmethod
    def forward(ctx, x):
        """Compute tanh(X) in X's shape and retain the local slope information."""
        # Reuse the bounded output instead of evaluating hyperbolic cosines.
        y = be.xp.tanh(x)
        ctx.save(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        """Return G*(1-Y^2) in the original input shape."""
        value, = ctx.saved
        return (grad * (1 - value*value),)


def _normalize(x, axis):
    # Center by a common maximum per group without changing its probabilities.
    shifted = x - x.max(axis=axis, keepdims=True)
    # Every nonempty finite group contributes at least one exponential of zero.
    weights = be.xp.exp(shifted)
    return shifted, weights, weights.sum(axis=axis, keepdims=True)


class Softmax(Function):
    """Normalize exp(X) along A, preserving S. Return P*(G-sum(G*P,A))."""

    @staticmethod
    def forward(ctx, x, axis=-1):
        """Return probabilities P in X's shape using a shifted exponential."""
        # Keep only the probabilities needed by the Jacobian product.
        _, weights, total = _normalize(x, axis)
        p = weights / total
        ctx.save(p, axis)
        return p

    @staticmethod
    def backward(ctx, grad):
        """Apply diag(P)-P*P.T to G separately in each group along A."""
        # The weighted mean accounts for every neighbor sharing the denominator.
        p, axis = ctx.saved
        mean = (grad*p).sum(axis=axis, keepdims=True)
        return (p * (grad - mean),)


class LogSoftmax(Function):
    """Return log probabilities of shape S. Backward is G-P*sum(G,A)."""

    @staticmethod
    def forward(ctx, x, axis=-1):
        """Compute shifted X minus log(sum(exp(shifted X), A)) in shape S."""
        # Take the log of the sum before division can underflow small probabilities.
        shifted, weights, total = _normalize(x, axis)
        if ctx.recording:
            ctx.save(weights / total, axis)
        return shifted - be.xp.log(total)

    @staticmethod
    def backward(ctx, grad):
        """Subtract the shared log-normalizer derivative P*sum(G,A) from G."""
        # Retain the axis so each sum broadcasts only over its own group.
        p, axis = ctx.saved
        return (grad - p * grad.sum(axis=axis, keepdims=True),)
