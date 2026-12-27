"""Reductions and their shape-preserving adjoints."""

# Normalize axes as exact integers without silently truncating fractions.
from math import prod
from operator import index

from avalanche import backend as be
from avalanche.function import Function


def _axes(axis, ndim):
    # A missing axis reduces the full input including the scalar case.
    if axis is None:
        return tuple(range(ndim))
    # Preserve the distinction between no axes and all axes.
    raw = axis if isinstance(axis, tuple) else (axis,)
    axes = tuple(index(a) for a in raw)
    # Reject invalid indices before converting negative axes.
    if any(a < -ndim or a >= ndim for a in axes):
        raise ValueError("Reduction axis out of range")
    # Canonical order gives tuple reductions a consistent C-order interpretation.
    axes = tuple(sorted(a % ndim for a in axes))
    if len(set(axes)) != len(axes):
        raise ValueError("Duplicate reduction axis")
    return axes


def _expanded(grad, shape, axes):
    # Restore unit dimensions even when forward dropped the reduced axes.
    kept = tuple(1 if i in axes else n for i, n in enumerate(shape))
    return be.xp.broadcast_to(grad.reshape(kept), shape)


class Sum(Function):
    """Sum axes A of shape S. Backward replicates each upstream value across A."""

    @staticmethod
    def forward(ctx, x, axis=None, keepdims=False):
        """Reduce X along A, retaining unit axes on request for later broadcasting."""
        # Only the input shape and axes are needed to replicate the seed.
        axes = _axes(axis, x.ndim)
        ctx.save(x.shape, axes)
        return x.sum(axis=axes, keepdims=keepdims)

    @staticmethod
    def backward(ctx, grad):
        """Expand G to shape S because each summand has unit derivative."""
        # Broadcast a view instead of materializing a repeated tensor.
        return (_expanded(grad, *ctx.saved),)


class Mean(Function):
    """Average groups of N values along A. Each input receives G/N."""

    @staticmethod
    def forward(ctx, x, axis=None, keepdims=False):
        """Compute sum(X)/N with reduced axes removed or retained as ones."""
        # Count only the dimensions in each averaging group.
        axes = _axes(axis, x.ndim)
        ctx.save(x.shape, axes, prod(x.shape[a] for a in axes))
        return x.mean(axis=axes, keepdims=keepdims)

    @staticmethod
    def backward(ctx, grad):
        """Expand G/N to the input shape, sharing weight equally."""
        # Divide the smaller upstream array before expanding it.
        shape, axes, count = ctx.saved
        return (_expanded(grad/count, shape, axes),)


class Var(Function):
    """Population variance mean((X-M)^2) on A. Return 2G*(X-M)/N to shape S."""

    @staticmethod
    def forward(ctx, x, axis=None, keepdims=False):
        """Center each reduction group and average the squared deviations."""
        # Keep singleton axes when centering so subtraction broadcasts correctly.
        axes = _axes(axis, x.ndim)
        centered = x - x.mean(axis=axes, keepdims=True)
        # The centered residuals also determine the local slope.
        ctx.save(centered, axes, prod(x.shape[a] for a in axes))
        return (centered*centered).mean(axis=axes, keepdims=keepdims)

    @staticmethod
    def backward(ctx, grad):
        """Return 2G*(X-M)/N in shape S. The centered residuals sum to zero."""
        # The derivative through the group mean cancels after summing residuals.
        centered, axes, count = ctx.saved
        return (_expanded(grad*2/count, centered.shape, axes) * centered,)


class Max(Function):
    """Reduce axes A by maximum. Route G to the first winning index in C order."""

    @staticmethod
    def forward(ctx, x, axis=None, keepdims=False):
        """Return the maximum over each group and retain one flat winner per group."""
        # Sort reduced axes by original position so tuple order cannot break ties.
        axes = _axes(axis, x.ndim)
        rest = tuple(i for i in range(x.ndim) if i not in axes)
        # Each row now represents one group in the original logical C order.
        order = rest + axes
        moved = x.transpose(order)
        rows = moved.reshape(prod(x.shape[i] for i in rest), prod(x.shape[i] for i in axes))
        # Record only one integer per output instead of a full equality mask.
        if ctx.recording:
            ctx.save(rows.argmax(axis=1), rows.shape, moved.shape, order)
        # Reinsert reduced unit axes if requested by the caller.
        shape = tuple(1 if i in axes else n for i, n in enumerate(x.shape)
                      if keepdims or i in rest)
        return rows.max(axis=1).reshape(shape)

    @staticmethod
    def backward(ctx, grad):
        """Scatter each G to its winning column and restore the original shape."""
        # Distinct rows never conflict, so direct assignment is sufficient.
        winners, shape, moved, order = ctx.saved
        dx = be.xp.zeros(shape, dtype=grad.dtype)
        dx[be.xp.arange(shape[0]), winners] = grad.reshape(-1)
        # Undo the permutation after restoring all the original axis lengths.
        inverse = tuple(order.index(i) for i in range(len(order)))
        return (dx.reshape(moved).transpose(inverse),)
