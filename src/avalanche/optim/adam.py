"""Adaptive moment estimates with coupled or decoupled decay."""

from math import isfinite

from avalanche import backend as be
from .optimizer import Optimizer


class Adam(Optimizer):
    """For each S-shaped derivative track EMAs of G and G² with per-leaf bias correction."""

    decoupled = False

    def __init__(self, params, lr=1e-3, betas=(.9, .999), eps=1e-8, weight_decay=0.):
        super().__init__(params, lr, weight_decay)
        if len(betas) != 2 or not all(0 <= b < 1 for b in betas):
            raise ValueError("Invalid betas")
        if not isfinite(eps) or eps <= 0:
            raise ValueError("Expected positive epsilon")
        self.betas = tuple(betas)
        self.eps = eps

    def _update(self, value, grad, state):
        if self.weight_decay:
            if self.decoupled:
                value = value * (1 - self.lr*self.weight_decay)
            else:
                grad = grad + self.weight_decay*value
        if not state:
            state.update(step=0, m=be.xp.zeros_like(value), v=be.xp.zeros_like(value))
        a, b = self.betas
        state["step"] += 1
        t = state["step"]
        m, v = state["m"], state["v"]
        m *= a
        m += (1-a)*grad
        v *= b
        v += (1-b)*grad**2
        # Epsilon belongs outside the square root of the corrected moment.
        return value - self.lr*(m/(1-a**t))/(be.xp.sqrt(v/(1-b**t)) + self.eps)


class AdamW(Adam):
    """Shrink P by (1-lr*wd) while moments see only dL/dP, all shape S."""

    decoupled = True

    def __init__(self, params, lr=1e-3, betas=(.9, .999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, lr, betas, eps, weight_decay)
