import json
import zlib

import numpy as np
import pytest

from avalanche import backend as be
from avalanche.data import datasets as ds
from experiments import prepare_data as prep


@pytest.fixture(params=["mnist", "fashion_mnist", "cifar10"])
def cache(request, tmp_path, monkeypatch):
    name = request.param
    shape = (2, 3, 3) if name == "cifar10" else (2, 3)
    monkeypatch.setitem(ds.SPECS, name, (5012, 4, shape))
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(5012, *shape), dtype=np.uint8)
    labels = np.arange(5012, dtype=np.int64) % 10
    arrays = (images, labels, np.zeros((4, *shape), dtype=np.uint8), labels[:4])
    prep.cache_dataset(tmp_path, name, arrays, "fixture")
    return tmp_path, name, arrays


def test_split_and_stats(cache):
    root, name, (images, labels, _, _) = cache
    key = (zlib.crc32(b"split"),)
    perm = np.random.default_rng(np.random.SeedSequence(12345, spawn_key=key)).permutation(5012)
    train = images[perm[:-5000]] / 255
    axes = (0, 1, 2)
    mean, std = train.mean(axis=axes), train.std(axis=axes)
    info = json.loads((root / "MANIFEST.json").read_text())[name]
    np.testing.assert_allclose(info["mean"], np.atleast_1d(mean), rtol=1e-12)
    np.testing.assert_allclose(info["std"], np.atleast_1d(std), rtol=1e-12)
    load = getattr(ds, "load_" + name)
    for part, indices in [("train", perm[:-5000]), ("val", perm[-5000:])]:
        x, y = load(part, root)
        expected = (images[indices]/255 - mean) / std
        if name == "cifar10":
            expected = expected.transpose(0, 3, 1, 2)
        assert x.dtype == np.float32 and y.dtype == np.int64
        np.testing.assert_allclose(x, expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(y, labels[indices])
    try:
        be.set_default_dtype(np.float64)
        x, y = load("test", root)
        assert x.dtype == np.float64 and len(y) == 4
        np.testing.assert_array_equal(y, labels[:4])
    finally:
        be.set_default_dtype(np.float32)


@pytest.mark.parametrize("target", ["archive", "split", "shape"])
def test_refuse_corruption(cache, target):
    root, name, _ = cache
    if target == "archive":
        with (root / f"{name}.npz").open("ab") as f:
            f.write(b"damaged")
    elif target == "split":
        path = root / "splits.json"
        splits = json.loads(path.read_text())
        splits[name]["train"][0] = splits[name]["val"][0]
        path.write_text(json.dumps(splits))
    else:
        path = root / "MANIFEST.json"
        info = json.loads(path.read_text())
        info[name]["shapes"]["x_train"][0] = 17
        path.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        getattr(ds, "load_" + name)("train", root)


def test_verify_rejects_consistent_but_wrong_permutation(cache):
    # Swapping training positions leaves all moments and all counts unchanged.
    import hashlib
    root, name, _ = cache
    split_file = root / "splits.json"
    splits = json.loads(split_file.read_text())
    indices = splits[name]["train"]
    indices[0], indices[1] = indices[1], indices[0]
    split_file.write_text(json.dumps(splits))
    manifest = root / "MANIFEST.json"
    info = json.loads(manifest.read_text())
    order = np.array(indices + splits[name]["val"], dtype="<i8")
    info[name]["split_sha256"] = hashlib.sha256(order.tobytes()).hexdigest()
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="split"):
        prep.verify(root, name)


def test_refuse_incorrect_manifest_counts(cache):
    root, name, _ = cache
    path = root / "MANIFEST.json"
    info = json.loads(path.read_text())
    info[name]["counts"]["val"] -= 1
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        getattr(ds, "load_" + name)("val", root)


def test_training_avoids_test_members(cache, monkeypatch):
    root, name, _ = cache
    accessed = []
    original = np.lib.npyio.NpzFile.__getitem__

    def record(archive, key):
        accessed.append(key)
        return original(archive, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", record)
    getattr(ds, "load_" + name)("train", root)
    assert set(accessed) == {"x_train", "y_train"}
