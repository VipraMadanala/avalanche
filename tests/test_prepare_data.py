import gzip
from io import BytesIO
import struct

import numpy as np
import pytest

from experiments import prepare_data as prep


def test_primary_retries_and_fallback(monkeypatch, tmp_path):
    attempts = []

    def unavailable(*args):
        attempts.append(args)
        raise OSError("offline")

    monkeypatch.setattr(prep, "primary", unavailable)
    monkeypatch.setattr(prep, "fallback", lambda name, raw: "verified")
    assert prep.acquire("mnist", tmp_path) == "verified"
    assert len(attempts) == 4


def test_fallback_refuses_wrong_digest(monkeypatch, tmp_path):
    monkeypatch.setattr(prep, "urlopen", lambda *a, **kw: BytesIO(b"corrupt"))
    path = tmp_path / "sample.gz"
    with pytest.raises(ValueError, match="SHA-256"):
        prep.fetch("https://example.invalid/sample.gz", path, "0"*64)
    assert not path.exists()


def test_idx_decode(tmp_path):
    path = tmp_path / "example.gz"
    path.write_bytes(gzip.compress(struct.pack(">II", 2049, 3) + bytes([3, 5, 9])))
    np.testing.assert_array_equal(prep.read_idx(path), [3, 5, 9])
    path.write_bytes(gzip.compress(struct.pack(">II", 42, 3) + bytes([3, 5, 9])))
    with pytest.raises(ValueError):
        prep.read_idx(path)


def test_fallback_downloads_and_reuses_verified_idx(monkeypatch, tmp_path):
    import hashlib
    # Supply a real compressed payload to the downloader without using the network.
    images = gzip.compress(struct.pack(">IIII", 2051, 1, 1, 2) + bytes([23, 47]))
    labels = gzip.compress(struct.pack(">II", 2049, 1) + bytes([6]))
    data = [images, labels, images, labels]
    digests = tuple(hashlib.sha256(item).hexdigest() for item in data)
    monkeypatch.setitem(prep.SHA256, "mnist", digests)
    payloads = iter(data)
    monkeypatch.setattr(prep, "urlopen", lambda *a, **kw: BytesIO(next(payloads)))
    for _ in range(2):
        arrays, method = prep.fallback("mnist", tmp_path)
        assert method == "urllib"
        for x, y in (arrays[:2], arrays[2:]):
            np.testing.assert_array_equal(x, [[[23, 47]]])
            np.testing.assert_array_equal(y, [6])
            assert y.dtype == np.int64
