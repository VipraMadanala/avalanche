"""Contrast naive softmax and fused cross-entropy on a low-probability class."""
if __name__ == "__main__":
    from experiments import _runtime

import numpy as np

from avalanche import Tensor, nn


def demo():
    logits = np.array([[1000, 0, -1000]], dtype=np.float32)
    target = np.array([2], dtype=np.int64)
    # Expose overflow and underflow only in the deliberately naive expression.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        exp = np.exp(logits)
        naive = -np.log((exp/exp.sum())[0, target[0]])
    stable = np.logaddexp.reduce(logits[0].astype(np.float64)) - logits[0, target[0]]
    z = Tensor(logits, True)
    loss = nn.CrossEntropyLoss()(z, target)
    loss.backward()
    return dict(logits=logits.tolist(), target=int(target[0]), naive=str(naive),
                stable=float(stable), avalanche=loss.item(), gradient=z.grad.tolist())


if __name__ == "__main__":
    import argparse
    from experiments._outputs import add_root, writable
    from experiments._metadata import save_json
    parser = argparse.ArgumentParser()
    add_root(parser)
    args = parser.parse_args()
    result = demo()
    for key, value in result.items():
        print(key, value)
    save_json(writable(args.output_root)/"mlp_mnist/stability.json", result)
