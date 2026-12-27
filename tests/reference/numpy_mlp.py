"""A dense ReLU network with explicit matrix calculus."""

import numpy as np


def objective(x, labels, w, b, v, c):
    hidden = np.maximum(x.dot(w)+b, 0)
    scores = hidden.dot(v)+c
    rows = np.arange(len(x))
    probabilities = np.exp(scores - scores.max(1)[:, None])
    probabilities /= probabilities.sum(1)[:, None]
    loss = -np.log(probabilities[rows, labels]).mean()
    residual = (probabilities - np.eye(len(c))[labels])/len(x)
    upstream = residual.dot(v.T) * (hidden > 0)
    return loss, [x.T.dot(upstream), upstream.sum(0),
                  hidden.T.dot(residual), residual.sum(0)]
