"""Scalar learning rates stepped after each completed epoch."""

import math


class _Scheduler:
    def __init__(self, opt):
        self.opt = opt
        self.base_lr = opt.lr
        self.epoch = 0

    def step(self):
        self.epoch += 1
        self.opt.lr = self._rate()

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if k != "opt"}

    def load_state_dict(self, state):
        if state.keys() != self.state_dict().keys():
            raise ValueError("Incompatible scheduler")
        vars(self).update(state)
        self.opt.lr = self._rate()


class StepLR(_Scheduler):
    """Set lr(t) = lr(0) gamma^floor(t/step_size), outside autograd."""

    def __init__(self, opt, step_size, gamma):
        super().__init__(opt)
        if step_size <= 0 or gamma < 0:
            raise ValueError("Invalid step schedule")
        self.step_size, self.gamma = step_size, gamma

    def _rate(self):
        return self.base_lr * self.gamma**(self.epoch // self.step_size)


class CosineAnnealingLR(_Scheduler):
    """Set lr(t) = min + (base-min)(1+cos(pi*t/T_max))/2."""

    def __init__(self, opt, T_max, eta_min=0.):
        super().__init__(opt)
        if T_max <= 0 or eta_min < 0:
            raise ValueError("Invalid cosine schedule")
        self.T_max, self.eta_min = T_max, eta_min

    def _rate(self):
        factor = (1 + math.cos(math.pi*self.epoch/self.T_max))/2
        return self.eta_min + (self.base_lr-self.eta_min)*factor
