"""Array operations and reproducible host randomness shared across the library."""

# Require exact integer dimensions before constructing low-level memory views.
from operator import index
# Stable stream identifiers must survive interpreter restarts.
import zlib

# Keep a permanent host reference for data, files and random numbers.
import numpy as np

# Keep the public array namespace for existing callers.
xp = np
# Use single precision for training unless a caller requests double precision.
DEFAULT_DTYPE = np.float32
# Provide deterministic named streams before the first explicit seed.
_root = np.random.SeedSequence(0)
_streams = {}


def make_rng(seed: int) -> np.random.Generator:
    """Create an independent host generator from a scalar seed, outside backward."""
    # Preserve the original mapping from seed to random draws.
    return np.random.default_rng(seed)


def seed(n: int) -> None:
    """Set the scalar root entropy for future streams. No derivative applies."""
    # Existing generators retain their current position.
    global _root
    _root = np.random.SeedSequence(n)
    _streams.clear()


def rng_for(name: str) -> np.random.Generator:
    """Start a host stream keyed by CRC32(name). No derivative applies."""
    # Derive the child key independently of stream creation order.
    key = (zlib.crc32(name.encode()),)
    # Callers retain the generator to advance it across batches.
    return np.random.default_rng(np.random.SeedSequence(_root.entropy, spawn_key=key))


def next_rng(name: str) -> np.random.Generator:
    """Allocate a reproducible child without restarting previous layers' streams."""
    if name not in _streams:
        _streams[name] = rng_for(name)
    return np.random.default_rng(_streams[name].integers(0, 2**63, dtype=np.uint64))


def set_backend(name: str) -> None:
    """Select the array module by name. Configuration has no backward pass."""
    if name != "numpy":
        raise ValueError(f"Unknown backend: {name}")


def get_backend_name() -> str:
    """Read the current module name. Configuration has no backward pass."""
    # Derive the name from the binding so the two cannot disagree.
    return xp.__name__


def set_default_dtype(dtype) -> None:
    """Select float32 or float64 for future tensors. No derivative applies."""
    # Keep the original public attribute synchronized with the getter.
    global DEFAULT_DTYPE
    kind = np.dtype(dtype).type
    # Integral arrays are reserved for indices and labels.
    if kind not in (np.float32, np.float64):
        raise ValueError("Expected float32 or float64")
    DEFAULT_DTYPE = kind


def get_default_dtype() -> type:
    """Read the default floating type. Configuration has no backward pass."""
    # Look up the current value at the point of allocation.
    return DEFAULT_DTYPE


def asarray(obj, dtype=None):
    """Move values of shape S to the active backend, preserving S outside backward."""
    # Preserve label and index types unless the caller requests a conversion.
    return xp.asarray(obj, dtype=dtype)


def to_numpy(arr) -> np.ndarray:
    """Return the same values and shape S on the host, outside backward."""
    return np.asarray(arr)


def scatter_add(target, index, values) -> None:
    """Accumulate broadcastable values into target[index] for gather backward.

    For each input position j, add sum(values[k] for index[k] == j).
    This primitive mutates the gradient buffer without building a graph.
    """
    # Buffered advanced assignment would lose repeated contributions.
    np.add.at(target, index, values)


def windows(x, kh: int, kw: int, stride: int):
    """Read NCHW as (N,C,OH,OW,kh,kw) with OH = 1 + (H-kh)//stride and likewise OW.

    Entry (n,c,i,j,u,v) reads x[n,c,i*stride+u,j*stride+v]. The adjoint
    sums overlapping contributions at those coordinates. Never write to this view.
    """
    # Validate bounds before forming a view that bypasses normal index checking.
    n, c, h, w = x.shape
    kh, kw, stride = index(kh), index(kw), index(stride)
    if min(kh, kw, stride) < 1 or kh > h or kw > w:
        raise ValueError("Expected positive stride and a kernel fitting the input")
    # Only full windows fit, even when the final stride leaves a remainder.
    shape = (n, c, 1 + (h-kh)//stride, 1 + (w-kw)//stride, kh, kw)
    # Derive byte offsets from the actual input, including reversed slices.
    sn, sc, sh, sw = x.strides
    strides = (sn, sc, stride*sh, stride*sw, sh, sw)
    return xp.lib.stride_tricks.as_strided(x, shape=shape, strides=strides, writeable=False)
