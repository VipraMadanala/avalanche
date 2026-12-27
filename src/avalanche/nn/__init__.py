"""Building blocks for dense networks."""

from .module import Module, Parameter
from .containers import Sequential
from .layers import Linear, ReLU, Flatten, Dropout
from .loss import CrossEntropyLoss
