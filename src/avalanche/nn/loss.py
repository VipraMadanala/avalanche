"""Loss modules."""

from .functional import cross_entropy
from .module import Module


class CrossEntropyLoss(Module):
    """Mean NLL of (N,C) logits and (N,) labels. Slope (softmax - onehot)/N."""

    def forward(self, logits, int_labels):
        return cross_entropy(logits, int_labels)
