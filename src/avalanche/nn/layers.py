"""Dense and pointwise modules."""

import math

from avalanche import backend as be
from . import functional as F
from . import init as initializers
from .module import Module, Parameter


class Linear(Module):
    """X(...,in) W(in,out) + b(out). Adjoints G W.T, X.T G and sum(G) over examples."""

    def __init__(self, in_features, out_features, bias=True, init="he"):
        super().__init__()
        if min(in_features, out_features) <= 0:
            raise ValueError("Feature counts must be positive")
        methods = {"he": initializers.he_normal, "xavier": initializers.xavier_uniform,
                   "normal": lambda s: initializers.normal(s, std=.01),
                   "zeros": initializers.zeros}
        if init not in methods:
            raise ValueError("Unknown initialization")
        self.weight = Parameter(methods[init]((in_features, out_features)))
        self.bias = Parameter(initializers.zeros((out_features,))) if bias else None

    def forward(self, x):
        out = x @ self.weight
        return out + self.bias if self.bias is not None else out


class ReLU(Module):
    """S to S by max(X,0). Backward passes G only where X > 0."""

    def forward(self, x):
        return F.relu(x)


class Flatten(Module):
    """(N,...) to (N, product(...)). Backward restores the original shape."""

    def forward(self, x):
        return x.reshape(len(x), math.prod(x.shape[1:]))


class Dropout(Module):
    """Multiply X and its adjoint by the same Bernoulli(1-p)/(1-p) mask of shape S."""

    def __init__(self, p, rng=None):
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError("Expected 0 <= p < 1")
        self.p = p
        self.rng = be.next_rng("dropout") if rng is None else rng

    def forward(self, x):
        return F.dropout(x, self.p, self.training, self.rng)
