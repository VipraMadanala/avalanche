"""Shape transformations, indexed reads and concatenation."""

# Freeze mutable indices and locate boundaries using host shape metadata.
from copy import deepcopy
from itertools import accumulate

# Keep numerical operations on the selected backend.
from avalanche import backend as be
from avalanche.function import Function


class Reshape(Function):
    """Map S to T without changing the element count. Backward reshapes G to S."""

    @staticmethod
    def forward(ctx, x, shape):
        """Reinterpret the logical C-order sequence in shape T."""
        # Save the original shape even when T includes an inferred dimension.
        ctx.save(x.shape)
        return x.reshape(shape)

    @staticmethod
    def backward(ctx, grad):
        """Restore the input shape S without changing the order of G."""
        # The inverse reshape uses the same logical order as forward.
        old, = ctx.saved
        return (grad.reshape(old),)


class Transpose(Function):
    """Permute S by P. Backward permutes G by the inverse of P."""

    @staticmethod
    def forward(ctx, x, axes):
        """Return X with dimensions S[P[i]] and retain the inverse permutation."""
        # Let the array backend validate axis count, range and uniqueness.
        result = x.transpose(axes)
        # Resolve negative axes before computing where each input dimension moved.
        order = tuple(a % x.ndim for a in axes)
        ctx.save(tuple(order.index(i) for i in range(x.ndim)))
        return result

    @staticmethod
    def backward(ctx, grad):
        """Return G with all original dimension positions restored."""
        # A general permutation need not be its own inverse.
        inverse, = ctx.saved
        return (grad.transpose(inverse),)


class GetItem(Function):
    """Read X[index]. Scatter-add G into zeros shaped like X for repeated indices."""

    @staticmethod
    def forward(ctx, x, index):
        """Select a subset of X with the backend's indexing shape rules."""
        # Freeze array and list indices in case the caller reuses an index buffer.
        if ctx.recording:
            ctx.save(x.shape, deepcopy(index))
        return x[index]

    @staticmethod
    def backward(ctx, grad):
        """For each input j, sum G[k] across all selected positions mapping to j."""
        # Positions never selected in forward must have a zero derivative.
        shape, index = ctx.saved
        dx = be.xp.zeros(shape, dtype=grad.dtype)
        # An unbuffered scatter keeps repeated contributions.
        be.scatter_add(dx, index, grad)
        return (dx,)


class Concatenate(Function):
    """Join shapes along A, summing their A lengths. Backward splits G at the joins."""

    @staticmethod
    def forward(ctx, *arrays, axis=0):
        """Join arrays along one axis and save cumulative internal boundaries."""
        # Backend validation handles unequal ranks and incompatible dimensions.
        result = be.xp.concatenate(arrays, axis=axis)
        # Prefix lengths also handle empty inputs and repeated boundaries.
        cuts = tuple(accumulate(a.shape[axis] for a in arrays[:-1]))
        ctx.save(cuts, axis)
        return result

    @staticmethod
    def backward(ctx, grad):
        """Route a separate slice of G to each original shape."""
        # The traversal will sum slices belonging to the same tensor.
        cuts, axis = ctx.saved
        return tuple(be.xp.split(grad, cuts, axis=axis))


def concatenate(tensors, axis=0):
    """Join tensor lengths along axis. Backward splits G by the original lengths."""
    # Keep every operand as its own graph edge, including repeated inputs.
    return Concatenate.apply(*tensors, axis=axis)
