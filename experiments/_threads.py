"""Import before any package that could initialize a numerical runtime."""
import os

# Support both direct scripts and modules launched from the repository root.
if __package__:
    from . import config
else:
    import config

# Allow a fresh sweep worker or a determinism test to select its own pin.
THREADS = int(os.environ.get("AVALANCHE_THREADS", config.THREADS))
if THREADS < 1:
    raise ValueError("Thread count must be positive")
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = str(THREADS)
