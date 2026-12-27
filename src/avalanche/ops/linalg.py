"""Matrix products and their adjoints."""

from avalanche import backend as be
from avalanche.function import Function, unbroadcast


def _product(a, b):
    # BLAS can consume transposed views directly on the measured MLP shapes.
    return a @ b


class MatMul(Function):
    """Map (...,M,K) and (...,K,N) to (...,M,N). Sum G @ B.T and A.T @ G over copies."""

    @staticmethod
    def forward(ctx, a, b):
        """Compute A @ B, retaining the opposite operand for each local derivative."""
        # Leading dimensions broadcast while the final pair carries matrix axes.
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("Expected two matrices or batches of matrices")
        ctx.save(a, b)
        return _product(a, b)

    @staticmethod
    def backward(ctx, grad):
        """Map (M,N) to (M,K) by G @ B.T and (K,N) by A.T @ G."""
        # Transpose just the matrix axes, keeping batches in their original order.
        a, b = ctx.saved
        da = _product(grad, b.swapaxes(-1, -2))
        db = _product(a.swapaxes(-1, -2), grad)
        # A shared operand receives all contributions from its broadcast batches.
        return unbroadcast(da, a.shape), unbroadcast(db, b.shape)
