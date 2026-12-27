"""First-order descent with optional momentum."""

from .optimizer import Optimizer


class SGD(Optimizer):
    """For P of shape S use G=dL/dP+wd*P and V=mu*V+G, both of shape S."""

    def __init__(self, params, lr, momentum=0., nesterov=False, weight_decay=0.):
        super().__init__(params, lr, weight_decay)
        if not 0 <= momentum < 1 or (nesterov and momentum == 0):
            raise ValueError("Invalid momentum for SGD")
        self.momentum = momentum
        self.nesterov = nesterov

    def _update(self, value, grad, state):
        if self.weight_decay:
            grad = grad + self.weight_decay*value
        if self.momentum:
            velocity = self.momentum*state.get("velocity", 0.) + grad
            state["velocity"] = velocity
            grad = grad + self.momentum*velocity if self.nesterov else velocity
        return value - self.lr*grad
