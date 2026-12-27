"""Controlled leaf updates and portable optimizer snapshots."""

from copy import deepcopy
from math import isfinite

from avalanche import backend as be, no_grad


class Optimizer:
    """Apply one update per used leaf, preserving storage, shape and dtype."""

    def __init__(self, params, lr, weight_decay):
        self.params = list(params)
        if not self.params or len(set(self.params)) != len(self.params):
            raise ValueError("Expected unique parameters")
        if any(p._ctx is not None or not p.requires_grad for p in self.params):
            raise ValueError("Expected differentiable leaves")
        if not all(isfinite(x) and x >= 0 for x in (lr, weight_decay)):
            raise ValueError("Invalid learning rate or decay")
        self.lr = lr
        self.weight_decay = weight_decay
        self._state = [{} for _ in self.params]

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        """Consume dL/dP arrays without recording an update in the graph."""
        with no_grad():
            for p, state in zip(self.params, self._state):
                if p.grad is None:
                    continue
                g = be.asarray(p.grad, dtype=p.dtype)
                if g.shape != p.shape:
                    raise ValueError("Gradient shape mismatch")
                p.assign(self._update(p._data, g, state))

    def _update(self, value, grad, state):
        raise NotImplementedError

    def state_dict(self):
        """Save hyperparameters and per-leaf slots in stable parameter order."""
        return deepcopy(dict(kind=type(self).__name__, slots=self._state,
                             options={k: v for k, v in vars(self).items()
                                      if k not in ("params", "_state")}))

    def load_state_dict(self, state):
        if state["kind"] != type(self).__name__ or len(state["slots"]) != len(self.params):
            raise ValueError("Incompatible optimizer state")
        options = state["options"]
        if options.keys() != self.state_dict()["options"].keys():
            raise ValueError("Invalid optimizer options")
        for p, slot in zip(self.params, state["slots"]):
            for k, value in slot.items():
                if k != "step" and (value.shape != p.shape or value.dtype != p.dtype):
                    raise ValueError("Incompatible optimizer buffer")
        self._state = deepcopy(state["slots"])
        vars(self).update(deepcopy(options))
