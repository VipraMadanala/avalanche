"""Verified host datasets. Training and validation never decode test arrays."""

# Use standard library tools for file integrity and portable cache paths.
import hashlib
import json
from pathlib import Path

# Dataset processing always stays on the host.
from avalanche import backend as be

# Fix counts and image layouts independently of downloaded metadata.
SPECS = {"mnist": (60000, 10000, (28, 28)),
         "fashion_mnist": (60000, 10000, (28, 28)),
         "cifar10": (50000, 10000, (32, 32, 3))}
# Keep the validation tail identical for all training seeds.
HOLDOUT = 5000


def _digest(path):
    # Hash the exact archive bytes before decoding any arrays.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _shapes(name):
    # Labels have one entry per image in each partition.
    train, test, shape = SPECS[name]
    return {"x_train": [train, *shape], "y_train": [train],
            "x_test": [test, *shape], "y_test": [test]}


def _check_pair(x, y, shapes, part):
    # Compare to the hard-coded contract even if the manifest was edited.
    if list(x.shape) != shapes[f"x_{part}"] or list(y.shape) != shapes[f"y_{part}"]:
        raise ValueError(f"Unexpected {part} array shape")
    # Reject floating labels or scaled images in a raw cache.
    if x.dtype != be.np.uint8 or y.dtype != be.np.int64:
        raise ValueError(f"Unexpected {part} array dtype")
    # Guard downstream class indexing against negative or out-of-range labels.
    if y.min() < 0 or y.max() >= 10:
        raise ValueError("Labels must be in [0, 9]")


def _read(name, root, part):
    # Resolve metadata relative to the requested cache, never the package.
    root = Path(root)
    path = root / f"{name}.npz"
    info = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))[name]
    # Verify file contents and independently known dimensions.
    if info["sha256"] != _digest(path) or info["shapes"] != _shapes(name):
        raise ValueError(f"Invalid {name} archive or manifest")
    # Compare declared counts against the fixed dataset sizes and validation tail.
    train, test, _ = SPECS[name]
    if info["counts"] != dict(train=train-HOLDOUT, val=HOLDOUT, test=test):
        raise ValueError(f"Invalid {name} partition counts")
    # The validation indices refer to the original training set.
    source = "test" if part == "test" else "train"
    with be.np.load(path, allow_pickle=False) as archive:
        # Decode only the requested pair to isolate the test set.
        x, y = archive[f"x_{source}"], archive[f"y_{source}"]
    _check_pair(x, y, info["shapes"], source)
    if source == "train":
        # Validate disjointness and completeness before applying the permutation.
        splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))[name]
        order = be.np.asarray(splits["train"] + splits["val"])
        if (len(splits["val"]) != HOLDOUT or order.dtype.kind not in "iu"
                or not be.np.array_equal(be.np.sort(order), be.np.arange(len(x)))):
            raise ValueError("Invalid training and validation partition")
        # Detect changes of order even when membership is still valid.
        if hashlib.sha256(order.astype("<i8").tobytes()).hexdigest() != info["split_sha256"]:
            raise ValueError("Split digest mismatch")
        x, y = x[splits[part]], y[splits[part]]
    return x, y, info


def _load(name, part, root):
    # Require explicit test selection by the final evaluation caller.
    if part not in ("train", "val", "test"):
        raise ValueError("Expected train, val or test")
    x, y, info = _read(name, root, part)
    # Match the requested floating precision throughout preprocessing.
    dtype = be.get_default_dtype()
    mean, std = (be.np.asarray(info[key], dtype=dtype) for key in ("mean", "std"))
    # One statistic per channel broadcasts over the spatial dimensions.
    channels = 3 if name == "cifar10" else 1
    if (mean.shape != (channels,) or std.shape != (channels,) or (std <= 0).any()
            or not be.np.isfinite([mean, std]).all()):
        raise ValueError("Invalid normalization statistics")
    # Reuse one floating buffer to bound memory for the full training set.
    values = x.astype(dtype)
    values /= 255
    values -= mean
    values /= std
    # The convolution interface expects channels before spatial coordinates.
    if name == "cifar10":
        values = values.transpose(0, 3, 1, 2)
    return values, y


def load_mnist(split="train", root="data"):
    """Return (N,28,28) standardized digits and (N,) labels.

    Use (x/255 - mean)/std from training. Host preparation has no backward.
    """
    # Keep the dataset key fixed while allowing an alternate cache root.
    return _load("mnist", split, root)


def load_fashion_mnist(split="train", root="data"):
    """Return (N,28,28) standardized garments and (N,) labels.

    Use (x/255 - mean)/std from training. Host preparation has no backward.
    """
    # Fashion images have their own statistics even though shapes match MNIST.
    return _load("fashion_mnist", split, root)


def load_cifar10(split="train", root="data"):
    """Return (N,3,32,32) standardized images and (N,) labels.

    Use per-channel (x/255 - mean)/std from training, outside backward.
    """
    # Apply channel statistics before converting HWC to CHW.
    return _load("cifar10", split, root)
