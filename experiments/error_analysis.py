"""Analyze saved decisions. No model or checkpoint is used."""
if __name__ == "__main__":
    from experiments import _runtime

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import config
from experiments._metadata import save_json


def confusions(truth, pred):
    """Rows are true classes. Rank unordered pairs by both off-diagonal counts."""
    matrix = np.bincount(10*truth.astype(int)+pred, minlength=100).reshape(10, 10)
    pairs = [[i, j, int(matrix[i,j]+matrix[j,i])] for i in range(10) for j in range(i+1,10)]
    return matrix, sorted(pairs, key=lambda item: -item[2])[:3]


def read_decisions(folder):
    record = json.loads((folder/"final.json").read_text())
    pred = np.load(folder/"test_predictions.npy", allow_pickle=False)
    if pred.shape != (10000,) or pred.dtype != np.uint8 or pred.max() > 9:
        raise ValueError("Invalid saved MNIST predictions")
    truth = pred.copy()
    for i, label in record["mistakes"]:
        truth[i] = label
    if (float((truth == pred).mean()) != record["test_acc"]
            or (pred != truth).sum() != len(record["mistakes"])):
        raise ValueError("Decisions disagree with the recorded final evaluation")
    return truth, pred


def draw_matrix(matrix, seed, folder):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.1,6.4), layout="constrained")
    ax = fig.subplots()
    # Square-root intensity keeps rare off-diagonal errors visible.
    ax.imshow(np.sqrt(matrix), cmap="Blues", vmin=0)
    for (i, j), count in np.ndenumerate(matrix):
        if count:
            ax.text(j, i, str(count), ha="center", va="center", fontsize=10,
                    color="white" if count > matrix.max()/2 else "#12344d")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit",
           title=f"MNIST decisions   /   Seed {seed}")
    fig.savefig(folder/"confusion.png", dpi=145)


def draw_errors(images, truth, pred, seed, folder):
    from matplotlib.figure import Figure
    indices = np.flatnonzero(truth != pred)[:24]
    fig = Figure(figsize=(9,7.5), layout="constrained")
    fig.suptitle(f"MNIST errors   /   Seed {seed}   /   True → predicted", weight="bold")
    for ax, i in zip(fig.subplots(4, 6).flat, indices):
        ax.imshow(images[i], cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(f"{truth[i]} → {pred[i]}", fontsize=11, color="#97361b")
        ax.set_axis_off()
    fig.savefig(folder/"errors.png", dpi=140)


def analyze(root):
    # Test pixels are used only for displaying the first 24 errors in dataset order.
    with np.load("data/mnist.npz", allow_pickle=False) as cache:
        images = cache["x_test"]
    labels = None
    for seed in config.SEEDS:
        folder = root/f"seed{seed}"
        truth, pred = read_decisions(folder)
        if labels is not None:
            np.testing.assert_array_equal(labels, truth)
        labels = truth
        matrix, pairs = confusions(truth, pred)
        save_json(folder/"errors.json", dict(matrix=matrix.tolist(), most_confused=pairs,
                                             display_ids=np.flatnonzero(pred != truth)[:24].tolist()))
        draw_matrix(matrix, seed, folder)
        draw_errors(images, truth, pred, seed, folder)
        print(seed, pairs)


def main(argv=None):
    from experiments._outputs import add_root, writable

    parser = argparse.ArgumentParser()
    add_root(parser)
    args = parser.parse_args(argv)
    analyze(writable(args.output_root)/"mlp_mnist")


if __name__ == "__main__":
    main()
