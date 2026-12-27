"""Acquire and validate the local host datasets from the project root."""
if __package__:
    from . import _runtime, config
    from ._outputs import add_root, writable
    from ._metadata import metadata, save_json
else:
    import _runtime
    from _outputs import add_root, writable
    import config
    from _metadata import metadata, save_json

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tarfile
import time
from urllib.request import urlopen
import zlib

import numpy as np

from avalanche import backend as be
from avalanche.data import datasets as ds


# Keep the two sets of identically named IDX archives in separate directories.
CLASSES = {"mnist": "MNIST", "fashion_mnist": "FashionMNIST", "cifar10": "CIFAR10"}
IDX_NAMES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
URLS = {
    "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "fashion_mnist": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "cifar10": "https://www.cs.toronto.edu/~kriz/",
}
# The IDX digests follow IDX_NAMES order. The binary archive has a single digest.
SHA256 = {
    "mnist": (
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
    "fashion_mnist": (
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"),
    "cifar10": ("c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",),
}
CIFAR_PYTHON_SHA = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


def digest(path):
    # Stream large files instead of allocating an archive-sized buffer.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def primary(name, raw):
    # Keep the dataset dependency out of training and library imports.
    from torchvision import datasets

    cls = getattr(datasets, CLASSES[name])
    arrays = []
    for split in (True, False):
        dataset = cls(root=raw, train=split, download=True)
        arrays.extend((np.asarray(dataset.data), np.asarray(dataset.targets, dtype=np.int64)))
    # Verify the primary archives against the pinned digests too.
    if name == "cifar10":
        files = [(raw / cls.filename, CIFAR_PYTHON_SHA)]
    else:
        files = [(Path(dataset.raw_folder) / file, sha)
                 for file, sha in zip(IDX_NAMES, SHA256[name], strict=True)]
    for path, sha in files:
        if digest(path) != sha:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return arrays, "torchvision"


def fetch(url, path, expected):
    # Reuse only complete, verified files after interruptions.
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and digest(path) == expected:
        return path
    partial = path.with_suffix(".part")
    with urlopen(url, timeout=90) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
    if digest(partial) != expected:
        raise ValueError(f"SHA-256 mismatch: {url}")
    partial.replace(path)
    return path


def read_idx(path):
    # Decode the big-endian IDX header before treating the payload as pixels.
    with gzip.open(path, "rb") as stream:
        magic, count = struct.unpack(">II", stream.read(8))
        if magic not in (2049, 2051):
            raise ValueError("Unknown IDX type")
        shape = (count,) if magic == 2049 else (count, *struct.unpack(">II", stream.read(8)))
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape)


def read_cifar(path):
    # Read only the named binary records. No archive paths are extracted.
    with tarfile.open(path, "r:gz") as archive:
        def batch(stem):
            file = archive.extractfile(f"cifar-10-batches-bin/{stem}.bin")
            return np.frombuffer(file.read(), dtype=np.uint8).reshape(10000, 3073)

        train = np.concatenate([batch(f"data_batch_{i}") for i in range(1, 6)])
        arrays = []
        for rows in (train, batch("test_batch")):
            # The first byte is the label, followed by three color planes.
            images = rows[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            arrays.extend((images, rows[:, 0].astype(np.int64)))
        return arrays


def fallback(name, raw):
    # Report exact manual destinations if either transfer or verification fails.
    names = ("cifar-10-binary.tar.gz",) if name == "cifar10" else IDX_NAMES
    sources = [(URLS[name]+file, raw/name/file, sha)
               for file, sha in zip(names, SHA256[name], strict=True)]
    try:
        paths = [fetch(*source) for source in sources]
    except (OSError, ValueError) as error:
        for url, path, _ in sources:
            print(f"{url} -> {path}")
        raise RuntimeError(f"Cannot retrieve {name}") from error
    if name == "cifar10":
        return read_cifar(paths[0]), "urllib"
    # Cache labels in the same integer type as the primary route.
    arrays = [read_idx(path) for path in paths]
    arrays[1::2] = [y.astype(np.int64) for y in arrays[1::2]]
    return arrays, "urllib"


def acquire(name, raw):
    # Make one initial request and up to three retries before direct download.
    for attempt in range(4):
        try:
            return primary(name, raw)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            print(f"{name} attempt {attempt+1}: {error!a}", flush=True)
    return fallback(name, raw)


def statistics(images, indices):
    # Count intensities in bounded chunks without allocating a full float64 copy.
    channels = 3 if images.ndim == 4 else 1
    bins = np.zeros((channels, 256), dtype=np.int64)
    for start in range(0, len(indices), 1024):
        pixels = images[indices[start:start+1024]].reshape(-1, channels)
        for channel in range(channels):
            bins[channel] += np.bincount(pixels[:, channel], minlength=256)
    # Compute the population moments of scaled pixels per channel.
    levels = np.arange(256, dtype=np.float64) / 255
    mean = np.average(np.broadcast_to(levels, bins.shape), axis=1, weights=bins)
    variance = np.average((levels - mean[:, None])**2, axis=1, weights=bins)
    return mean.tolist(), np.sqrt(variance).tolist()


def cache_dataset(root, name, arrays, source):
    # Reject invalid downloads before updating any public cache entry.
    x, y, xt, yt = arrays
    shapes = ds._shapes(name)
    ds._check_pair(x, y, shapes, "train")
    ds._check_pair(xt, yt, shapes, "test")
    # Seed separately for each dataset so download order cannot affect the split.
    be.seed(config.SPLIT_SEED)
    order = be.rng_for("split").permutation(len(x))
    train, val = order[:-ds.HOLDOUT], order[-ds.HOLDOUT:]
    mean, std = statistics(x, train)
    # Save raw bytes without changing CIFAR channel order.
    path = root / f"{name}.npz"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, x_train=x, y_train=y, x_test=xt, y_test=yt)
    temp.replace(path)
    # Record each dataset independently so a restart keeps completed downloads.
    info = dict(sha256=digest(path), shapes=shapes, source=source,
                counts=dict(train=len(train), val=len(val), test=len(yt)),
                mean=mean, std=std, seed=config.SPLIT_SEED,
                split_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
    for file, value in [("splits.json", dict(train=train.tolist(), val=val.tolist())),
                        ("MANIFEST.json", info)]:
        target = root / file
        contents = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
        contents[name] = value
        save_json(target, contents)


def verify(root, name):
    # Regenerate the required order independently of the cache writer and its digest.
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))[name]
    key = (zlib.crc32(b"split"),)
    reference = np.random.default_rng(np.random.SeedSequence(config.SPLIT_SEED, spawn_key=key))
    expected = reference.permutation(ds.SPECS[name][0])
    if not np.array_equal(splits["train"] + splits["val"], expected):
        raise ValueError(f"Unexpected split order for {name}")
    # Verify train and validation membership, dtypes, ranges and test structure.
    # No predictions or test statistics are computed here.
    for part in ("train", "val", "test"):
        x, y, info = ds._read(name, root, part)
        if len(y) != info["counts"][part]:
            raise ValueError(f"Invalid {part} size for {name}")
        if part == "train":
            if info["seed"] != config.SPLIT_SEED:
                raise ValueError(f"Unexpected split seed for {name}")
            # Recompute population statistics independently of the histogram.
            sums = np.zeros(len(info["mean"]))
            squares = np.zeros_like(sums)
            for start in range(0, len(x), 1024):
                chunk = x[start:start+1024].reshape(-1, len(sums)).astype(np.float64)
                sums += chunk.sum(axis=0)
                squares += np.square(chunk).sum(axis=0)
            count = x.size // len(sums)
            mean = sums / count / 255
            std = np.sqrt(squares / count / 255**2 - mean**2)
            np.testing.assert_allclose(mean, info["mean"], rtol=1e-12, atol=0)
            np.testing.assert_allclose(std, info["std"], rtol=1e-12, atol=0)
        del x, y
    return info


def main(argv=None):
    # Default to reusing verified caches. Rebuild only on explicit request.
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rebuild", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--mnist-only", action="store_true", help="MNIST only (default)")
    scope.add_argument("--all-datasets", action="store_true", help="Prepare every supported cache")
    add_root(parser)
    args = parser.parse_args(argv)
    output = writable(args.output_root)/"prepare_data"
    names = list(CLASSES) if args.all_datasets else ["mnist"]
    root = Path("data")
    root.mkdir(exist_ok=True)
    start = time.perf_counter()
    meta = metadata(config.SPLIT_SEED, _runtime.THREADS,
                    dict(holdout=ds.HOLDOUT, datasets=names, rebuild=args.rebuild, verify_only=args.verify_only))
    verified = {}
    for name in names:
        if not args.verify_only and (args.rebuild or not (root / f"{name}.npz").exists()):
            # The focused path uses only checksum-verified IDX files.
            fetch_arrays = acquire if args.all_datasets else fallback
            arrays, source = fetch_arrays(name, root / "raw")
            cache_dataset(root, name, arrays, source)
            del arrays
        verified[name] = verify(root, name)
        print(name, verified[name]["counts"], verified[name]["sha256"], flush=True)
    # Store only measured metadata and digests outside the ignored cache.
    meta["wall_seconds"] = time.perf_counter() - start
    report = "verification.json" if args.verify_only else "cache.json"
    save_json(output / report, dict(meta=meta, verified=verified))


if __name__ == "__main__":
    main()
