"""Direct NumPy equations, independent of the framework and its optimizer state."""

import numpy as np


def updates(kind, weights, lr, momentum=0., nesterov=False, weight_decay=None,
            betas=(.9, .999), eps=1e-8):
    wd = (.01 if kind == "AdamW" else 0.) if weight_decay is None else weight_decay
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    t = 0

    def step(grads):
        nonlocal t
        t += 1
        for j, w in enumerate(weights):
            g = grads[j].copy()
            if kind != "AdamW":
                g += wd*w
            if kind == "SGD":
                first[j] = momentum*first[j] + g
                direction = g + momentum*first[j] if nesterov else first[j]
            else:
                a, b = betas
                first[j] += (1-a)*(g-first[j])
                second[j] += (1-b)*(g*g-second[j])
                direction = (first[j]/(1-a**t)) / (np.sqrt(second[j]/(1-b**t)) + eps)
                if kind == "AdamW":
                    direction += wd*w
            w -= lr*direction

    return step
