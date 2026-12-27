"""Select numerical threads before imports, preserving native defaults unless requested."""
import os

THREADS = None
if "AVALANCHE_THREADS" in os.environ:
    THREADS = int(os.environ["AVALANCHE_THREADS"])
    if THREADS < 1:
        raise ValueError("AVALANCHE_THREADS must be positive")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(THREADS)
