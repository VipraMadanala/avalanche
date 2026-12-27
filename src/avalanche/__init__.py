"""Public differentiation primitives."""

# Expose the graph interface without importing any verification dependency.
from avalanche.function import Function, is_grad_enabled, no_grad
from avalanche.tensor import Tensor
from avalanche.ops.shape import concatenate
