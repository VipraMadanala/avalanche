"""Atomic, pickle-free NumPy checkpoints."""

import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from avalanche import backend as be


def save(path, state_dict):
    """Store arrays at native precision and encode nested checkpoint metadata as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}

    def pack(value):
        if isinstance(value, be.np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("Object arrays cannot be stored safely")
            key = f"a{len(arrays)}"
            arrays[key] = value
            return {"__array__": key}
        if isinstance(value, be.np.generic):
            return value.item()
        raise TypeError("Unsupported checkpoint value")

    arrays["metadata"] = json.dumps(state_dict, default=pack, allow_nan=False)
    temp = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    try:
        with temp:
            be.np.savez(temp, **arrays)
        # Windows may briefly hold the previous checkpoint open after a read.
        for attempt in range(5):
            try:
                os.replace(temp.name, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(.01 * 2**attempt)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def load(path):
    """Return independent host arrays with their original shapes and dtypes."""
    with be.np.load(path, allow_pickle=False) as archive:
        def unpack(obj):
            if obj.keys() == {"__array__"}:
                return archive[obj["__array__"]]
            return obj
        return json.loads(archive["metadata"].item(), object_hook=unpack)
