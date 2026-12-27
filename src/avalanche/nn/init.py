"""Initial values are sampled outside the graph in the default floating dtype."""

import math

from avalanche import backend as be


def normal(shape, std):
    """Draw independent N(0, std²) entries in shape S."""
    return be.next_rng("init").normal(0, std, shape).astype(be.get_default_dtype())


def he_normal(shape):
    """For (in, out) followed by ReLU, compensate for half the second moment."""
    return normal(shape, math.sqrt(2 / shape[0]))


def xavier_uniform(shape):
    """Draw (in, out) uniformly with variance 2/(in+out)."""
    bound = math.sqrt(6 / sum(shape))
    return be.next_rng("init").uniform(-bound, bound, shape).astype(be.get_default_dtype())


def zeros(shape):
    """Return zeros of shape S, typically (out,) for bias."""
    return be.xp.zeros(shape, dtype=be.get_default_dtype())
