"""Reconstruct published evidence in a new directory without changing the archive."""

import argparse
import hashlib
import json
from pathlib import Path

from experiments._outputs import writable


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "b6594f1464ad69083d89ccd5845d6c99a588622a"
ABLATIONS = ("adamw", "baseline", "dropout0", "dropout5", "lr_high", "lr_low",
             "nesterov", "normal", "sgd", "xavier", "zeros")
DIGESTS = {
    "results/records/training.json": "e53e29bad067c46169729a05e092a77a677c42eb6a48c95ef61271774e282828",
    "results/records/threads.json": "bf12e05322a11f2d3f38bb36a8bc0e4bd503ba632ff1fb2cf24fb7effea07bbe",
    "results/benchmarks/steps/trials.json": "f2e4b52b86177f58d765b4b963ca10438a9bf5a509850db74a13f4ec95cee992"
}


def _inventory():
    training = {f"results/ablations/{name}" for name in ABLATIONS}
    training.add("results/mlp_mnist/repeat0")
    runs = {f"{folder}/{file}" for folder in training
            for file in ("meta.json", "log.csv", "initial.json", "final.json")}
    runs.update(f"results/overfit/seed{i}/{file}" for i in range(3)
                for file in ("log.csv", "final.json"))
    sweeps = ("results/thread_sweep", "results/thread_sweep_best_performance")
    threads = {f"{base}/summary.json" for base in sweeps}
    threads.add(f"{sweeps[1]}/power.json")
    for base in sweeps:
        for i in range(3):
            threads.add(f"{base}/seed{i}/meta.json")
            threads.update(f"{base}/seed{i}/threads{n}.json" for n in (4, 6, 8, 12, 16))
    return {
        "results/records/training.json": runs,
        "results/records/threads.json": threads,
        "results/benchmarks/steps/trials.json": {
            f"benchmarks/steps/{lib}{i}.json" for lib in ("torch", "avalanche") for i in range(3)}
    }


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate record key")
    return obj


def unpack(blob, expected, digest):
    """Validate the complete path set before using any path as an output name."""
    doc = json.loads(blob, object_pairs_hook=_unique)
    if doc["version"] != 1 or doc["source"] != SOURCE:
        raise ValueError("Unexpected record version or source")
    entries = doc["files"]
    if set(entries) != expected:
        raise ValueError("Unexpected record inventory")
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Group checksum mismatch")
    for key, record in entries.items():
        payload = record["text"].encode("utf8")
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            raise ValueError(f"Record checksum mismatch for {key}")
        yield key, payload


def export(destination, *, plots=False, root=ROOT):
    """Restore the measured inputs needed by the tests or just the plotting inputs."""
    target = writable(Path(destination))
    results = root / "results"
    for folder in [results/"mlp_mnist/repeat0", results/"ablations"]:
        if any(folder.rglob("test*")):
            raise ValueError(f"Unexpected test artifacts in {folder}")
    target.mkdir(parents=True, exist_ok=False)

    def emit(name, payload):
        path = Path(name)
        if plots:
            if path.name not in ("log.csv", "final.json") or path.parts[0] != "results":
                return
            path = path.relative_to("results")
        out = target/path
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as stream:
            stream.write(payload)

    for name, expected in _inventory().items():
        for key, payload in unpack((root/name).read_bytes(), expected, DIGESTS[name]):
            emit(key, payload)
    for path in results.rglob("*"):
        key = path.relative_to(root).as_posix()
        if key in DIGESTS or path.suffix not in {".png", ".json", ".csv", ".npy"}:
            continue
        if key.startswith("results/benchmarks/"):
            key = key.removeprefix("results/")
        elif key.startswith("results/ablations/curves/"):
            key = f"results/ablations/{path.stem}/curves.png"
        emit(key, path.read_bytes())
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    export(args.output_root, plots=True)
