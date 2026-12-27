"""Sequential composition."""

from .module import Module


class Sequential(Module):
    """Map X to f_n(...f_1(X)). Backward applies transposed Jacobians in reverse."""

    def __init__(self, *layers):
        super().__init__()
        for i, layer in enumerate(layers):
            if not isinstance(layer, Module):
                raise TypeError("Sequential expects modules")
            setattr(self, str(i), layer)

    def __getitem__(self, i):
        return tuple(self._modules.values())[i]

    def forward(self, x):
        for layer in self._modules.values():
            x = layer(x)
        return x
