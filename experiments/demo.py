"""Offline graph, numerical derivative, stability and MNIST demonstration."""
if __name__ == "__main__":
    from experiments import _runtime

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from avalanche import Tensor, nn, no_grad, optim
from avalanche.data.datasets import load_mnist
from avalanche.utils.gradcheck import gradcheck
from avalanche.utils.serialization import load
from experiments.error_analysis import read_decisions
from experiments.stability_demo import demo as stability
from experiments.train_mlp_mnist import Plan, build


ARCHIVE = Path(__file__).resolve().parents[1]/"results/mlp_mnist"


def record():
    return json.loads((ARCHIVE.parent/"delivery/seed0.json").read_text(encoding="utf8"))


def graph():
    """For L=sum(X*X+X), all three edges contribute to dL/dX=2X+1."""
    x = Tensor([[1, 2, 3]], requires_grad=True)
    loss = (x*x + x).sum()
    loss.backward()
    print("Loss", loss.item(), "gradient", x.grad.tolist())
    return loss.to_dot()


def numerical():
    """Check an elementwise vector output against a fixed random upstream vector."""
    def forward(a):
        x = Tensor(a)
        return (x*x+x).numpy()

    def backward(seed, a):
        x = Tensor(a, True)
        (x*x+x).backward(seed)
        return (x.grad,)

    relative, absolute = gradcheck(forward, backward, [np.array([1., 2., 3.])],
                                   rng=np.random.default_rng(0))[0]
    print(f"gradcheck relative L2 {relative:.3e}, max absolute {absolute:.3e}")


def checked(payload, expected, name):
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"{name} checksum mismatch")
    return io.BytesIO(payload)


def live(package=None):
    """Load verified parameters and compute fresh logits for validation rows 0 through 19."""
    seed = ARCHIVE/"seed0"
    spec = record()
    summary = json.loads((ARCHIVE/"summary.json").read_text(encoding="utf8"))
    dataset = json.loads((seed/"meta.json").read_text(encoding="utf8"))["dataset"]
    if any(spec[k] != dataset[k] for k in ("mean", "std", "split_sha256")):
        raise ValueError("Preprocessing disagrees with the training record")
    if package is not None:
        with zipfile.ZipFile(package) as bundle:
            if json.loads(bundle.read("preprocessing.json")) != spec:
                raise ValueError("Unexpected preprocessing manifest")
            weights = bundle.read("weights.npz")
            data = checked(bundle.read("validation.npz"), spec["validation_sha256"], "input")
        with np.load(data, allow_pickle=False) as val:
            x, y = val["images"].astype(np.float32), val["labels"]
        x /= 255
        x -= np.float32(spec["mean"][0])
        x /= np.float32(spec["std"][0])
    else:
        weights = (seed/"weights.npz").read_bytes()
        cache = json.loads(Path("data/MANIFEST.json").read_text(encoding="utf8"))["mnist"]
        if any(cache[k] != dataset[k] for k in ("sha256", "mean", "std", "split_sha256")):
            raise ValueError("Validation cache differs from the training record")
        x, y = (a[:20] for a in load_mnist("val"))
    if x.shape != (20,28,28) or y.shape != (20,):
        raise ValueError("Expected twenty validation images and labels")
    model = build(Plan())
    digest = summary["runs"]["seed0"]["weights_sha256"]
    model.load_state_dict(load(checked(weights, digest, "weights")))
    with no_grad():
        pred = model.eval()(Tensor(x)).numpy().argmax(1)
    print("Live validation | seed 0 | verified weights")
    for i, (guess, label) in enumerate(zip(pred, y, strict=True)):
        print(f"live row {i:02d}  predicted {guess}  label {label}")


def replay():
    """Read stored class IDs and mistake labels only. No test input or model is loaded."""
    truth, decisions = read_decisions(ARCHIVE/"seed0")
    print("Test replay | first 20 saved decisions | no new inference")
    for i in range(20):
        print(f"replay row {i:02d}  saved {decisions[i]}  label {truth[i]}")


def synthetic(epochs):
    """Optional, independent toy classification. No MNIST examples or files."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(64, 2)).astype(np.float32)
    y = (data[:, 0] > data[:, 1]).astype(np.int64)
    model = nn.Linear(2, 2, init="zeros")
    opt = optim.SGD(model.parameters(), lr=.2)
    for epoch in range(1, epochs+1):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(Tensor(data)), y)
        if not np.isfinite(loss.item()):
            raise FloatingPointError(f"Nonfinite synthetic loss at epoch {epoch}")
        loss.backward()
        opt.step()
        print(f"Synthetic epoch {epoch} loss {loss.item():.6f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="Path to Avalanche-MNIST-seed0.zip")
    parser.add_argument("--train-epochs", type=int, default=0, help="Optional synthetic epochs (0-20)")
    args = parser.parse_args(argv)
    if not 0 <= args.train_epochs <= 20:
        parser.error("Choose 0 to 20 synthetic epochs")
    if args.assets and not args.assets.is_file():
        parser.error(f"Missing --assets package: {args.assets}")
    print(graph())
    numerical()
    print("Stability", stability())
    try:
        if args.assets or (Path("results/mlp_mnist/seed0/weights.npz").is_file()
                           and Path("data/mnist.npz").is_file()):
            live(args.assets)
        else:
            print("Live validation unavailable. Supply --assets PATH/TO/Avalanche-MNIST-seed0.zip")
        replay()
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(f"Check model package and saved evidence: {exc}")
    if args.train_epochs:
        synthetic(args.train_epochs)


if __name__ == "__main__":
    main()
