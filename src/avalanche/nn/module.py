"""Parameter ownership and recursive model state."""

from avalanche import Tensor, backend as be, no_grad


class Parameter(Tensor):
    """Trainable leaf of shape S with accumulated derivative dL/dP of shape S."""

    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    """Callable tree of differentiable maps with shared parameter identity."""

    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        self.training = True

    def __setattr__(self, name, value):
        if "_parameters" in self.__dict__:
            # Replacing a layer must preserve its position in Sequential.
            for kind, registry in ((Parameter, self._parameters), (Module, self._modules)):
                if isinstance(value, kind):
                    registry[name] = value
                else:
                    registry.pop(name, None)
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        object.__delattr__(self, name)
        self._parameters.pop(name, None)
        self._modules.pop(name, None)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_parameters(self):
        """Yield each leaf once under its first dotted path, even for tied layers."""
        seen = set()

        def visit(module, prefix):
            for name, p in module._parameters.items():
                if p not in seen:
                    seen.add(p)
                    yield prefix + name, p
            for name, child in module._modules.items():
                yield from visit(child, prefix + name + ".")

        yield from visit(self, "")

    def parameters(self):
        return (p for _, p in self.named_parameters())

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode=True):
        """Select stochastic or deterministic behavior independently of recording."""
        self.training = bool(mode)
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self):
        """Copy each parameter to an independent array of its original shape."""
        return {name: p.numpy() for name, p in self.named_parameters()}

    def load_state_dict(self, state):
        params = dict(self.named_parameters())
        if params.keys() != state.keys():
            raise ValueError("Parameter names differ")
        # Validate all entries before invalidating a single graph.
        arrays = {k: be.asarray(state[k], dtype=p.dtype) for k, p in params.items()}
        if any(arrays[k].shape != p.shape for k, p in params.items()):
            raise ValueError("Parameter shape mismatch")
        with no_grad():
            for k, p in params.items():
                p.assign(arrays[k])
