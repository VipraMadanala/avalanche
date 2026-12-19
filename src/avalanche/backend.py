# Import NumPy for numerical computations
import numpy as np

# Set NumPy as the default computational backend
xp = np

# Set the default data type for tensors to 32-bit floating point
DEFAULT_DTYPE = np.float32


# Create a reproducible random number generator using a given seed
def make_rng(seed: int) -> np.random.Generator:
    # Return an independent random number generator
    return np.random.default_rng(seed)