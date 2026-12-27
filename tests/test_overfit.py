import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_memorization(seed):
    from experiments.overfit import train
    result, weights, history = train(seed)
    assert len(history) == 300
    assert result["initial_loss"] > 1.
    assert result["final_loss"] < .01
    assert result["final_acc"] == 1.
    assert len(weights) == 4


def test_single_thread_resume(tmp_path):
    code = """
from experiments import _threads
from experiments.overfit import train
from pathlib import Path
import sys
assert _threads.THREADS == 1
directory = Path(sys.argv[1])
if sys.argv[2] == "split":
    train(0, directory, steps=1)
_, weights, _ = train(0, directory, steps=6, resume=sys.argv[2]=="split")
print(b"".join(w.tobytes() for w in weights.values()).hex())
"""
    def run(name):
        return subprocess.check_output([sys.executable, "-c", code, str(tmp_path/name), name],
                                       env=dict(os.environ, AVALANCHE_THREADS="1"))
    a = run("full")
    assert len(a) > 1000 and a == run("repeat") == run("split")
