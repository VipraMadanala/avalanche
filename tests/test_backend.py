import numpy as np  # Import NumPy for reference comparisons

from avalanche import backend  # Import our backend module


def test_default_backend():  # Check the default computation library
    assert backend.xp is np  # NumPy must be the default backend


def test_default_dtype():  # Check the default numerical precision
    assert backend.DEFAULT_DTYPE is np.float32  # Expect 32-bit floating point


def test_seed_reproducibility():  # Check reproducibility of random numbers
    rng1 = backend.make_rng(42)  # Create the first seeded generator
    rng2 = backend.make_rng(42)  # Create another generator with the same seed

    a = rng1.random(5)  # Generate five random numbers
    b = rng2.random(5)  # Generate five random numbers again

    np.testing.assert_array_equal(a, b)  # Both sequences must match