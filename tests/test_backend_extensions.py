import zlib

import numpy as np
import pytest

from avalanche import backend as be


def test_selection_and_dtype():
    assert be.get_backend_name() == "numpy"
    with pytest.raises(ValueError):
        be.set_backend("unknown")
    assert be.xp is be.np is np
    try:
        be.set_default_dtype("float64")
        assert be.get_default_dtype() is be.DEFAULT_DTYPE is np.float64
        with pytest.raises(ValueError):
            be.set_default_dtype(np.int64)
        assert be.get_default_dtype() is np.float64
    finally:
        be.set_default_dtype(np.float32)


def test_streams():
    names = ("init", "data", "dropout", "augment", "split")
    for seed in (0, 1, 2, 12345):
        be.seed(seed)
        for name in names:
            key = (zlib.crc32(name.encode()),)
            ref = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
            np.testing.assert_array_equal(be.rng_for(name).random(8), ref.random(8))
        be.seed(seed)
        for name in reversed(names):
            first = be.rng_for(name).random(8)
            np.testing.assert_array_equal(first, be.rng_for(name).random(8))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_conversion_and_scatter(backend, dtype):
    assert be.get_backend_name() == backend
    x = be.asarray([0, 0, 0], dtype=dtype)
    idx = be.asarray(np.array([0, 2, 0], dtype=np.int32))
    assert idx.dtype == np.int32
    be.scatter_add(x, idx, be.asarray([1, 3, 4], dtype=dtype))
    assert x.dtype == dtype
    np.testing.assert_array_equal(be.to_numpy(x), [5, 0, 3])


def test_windows(backend):
    host = np.arange(2*3*7*12).reshape(2, 3, 7, 12)
    x = be.asarray(host)[:, :, ::-1, ::2]
    view = be.windows(x, 3, 2, 2)
    expected = np.lib.stride_tricks.sliding_window_view(
        host[:, :, ::-1, ::2], (3, 2), axis=(2, 3))
    np.testing.assert_array_equal(be.to_numpy(view), expected[:, :, ::2, ::2])
    if backend == "numpy":
        assert np.shares_memory(x, view)
        with pytest.raises(ValueError):
            view[...] = 0


@pytest.mark.parametrize("args", [(0, 1, 1), (1, 2, 0), (4, 1, 1), (2, 4, 1), (1, 1, -1)])
def test_windows_bounds(args):
    with pytest.raises(ValueError):
        be.windows(np.zeros((1, 1, 3, 3)), *args)
