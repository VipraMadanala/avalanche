"""Time matched synthetic CPU training steps in alternating fresh processes."""
from experiments import _runtime

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from avalanche import Tensor, nn
from experiments._metadata import _machine, metadata, save_json
from experiments._outputs import writable
from experiments.compare_pytorch import configure_torch, reference, rng_hash
from experiments.train_mlp_mnist import Plan, blas_threads, build, optimizer, peak_bytes


def digest(arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(array.tobytes())
    return h.hexdigest()


def worker(framework, seed):
    start = perf_counter()
    torch = configure_torch() if framework == "torch" else None
    info = metadata(seed, _runtime.THREADS, dict(device="cpu", dtype="float32",
                    batch=128, architecture=[784,512,256,10], dropout=.2, optimizer="Adam",
                    lr=.001, warmup=5, measured=50))
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((128,28,28), dtype=np.float32)
    y = rng.integers(10,size=128,dtype=np.int64)
    plan = Plan(seed=seed)
    source = build(plan)
    if torch:
        torch.manual_seed(seed)
        model = reference(source)
        opt = torch.optim.Adam(model.parameters(), lr=.001, betas=(.9,.999),
                               eps=1e-8, weight_decay=0.)
        x_input, labels = torch.from_numpy(x), torch.from_numpy(y)
        loss_fn = torch.nn.functional.cross_entropy
        weights = [p.detach().numpy().T for p in model.parameters()]
        info.update(torch=torch.__version__, interop_threads=torch.get_num_interop_threads())
    else:
        model, opt = source, optimizer(plan, source)
        x_input, labels = Tensor(x), y
        loss_fn = nn.CrossEntropyLoss()
        weights = [p.numpy() for p in model.parameters()]
    initial = digest(weights)
    times = []
    for step in range(55):
        before = perf_counter()
        opt.zero_grad()
        loss = loss_fn(model(x_input),labels)
        loss.backward()
        opt.step()
        elapsed = (perf_counter()-before)*1000
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite synthetic loss")
        if step == 0:
            first = value
        if step >= 5:
            times.append(elapsed)
    info.update(wall_seconds=perf_counter()-start, peak_working_set_bytes=peak_bytes(),
                end=_machine())
    return dict(framework=framework, seed=seed, inputs=digest([x,y]), initial=initial,
                dropout=[rng_hash(model[i].rng.bit_generator.state) for i in (3,6)],
                first_loss=first, raw_ms=times, median_ms=median(times), meta=info,
                requested_threads=_runtime.THREADS, blas_threads=blas_threads(),
                torch_threads=torch.get_num_threads() if torch else None)


def paired(rows):
    a,b = sorted(rows, key=lambda row: row["framework"])
    if (a["framework"], b["framework"]) != ("avalanche","torch"):
        raise ValueError("Expected one run per framework")
    if any(a[k] != b[k] for k in ("seed","initial","inputs","dropout")) or not math.isclose(
            a["first_loss"], b["first_loss"], rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Workload mismatch")
    for row in rows:
        if len(row["raw_ms"]) != 50 or not all(math.isfinite(t) and t>0 for t in row["raw_ms"]):
            raise ValueError("Invalid sample")
    count = a["blas_threads"]
    if (not count or count != b["torch_threads"] or count != b["blas_threads"]
            or any(r["requested_threads"] not in (None,count) for r in rows)):
        return None
    return median(a["raw_ms"])/median(b["raw_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=["torch","avalanche"])
    parser.add_argument("--seed", type=int, choices=[0,1,2])
    args = parser.parse_args()
    folder = writable(args.output)
    if args.worker:
        target = folder/f"{args.worker}{args.seed}.json"
        if target.exists():
            raise FileExistsError(target)
        save_json(target,worker(args.worker, args.seed))
        return
    folder.mkdir(parents=True, exist_ok=False)
    trials = []
    for seed in range(3):
        order = ["torch","avalanche"] if seed%2 else ["avalanche","torch"]
        rows = []
        for framework in order:
            subprocess.run([sys.executable,"-m","experiments.compare_steps","--output",str(folder),
                            "--worker",framework,"--seed",str(seed)], check=True)
            rows.append(json.loads((folder/f"{framework}{seed}.json").read_text()))
        trial = dict(seed=seed,order=order,ratio=paired(rows),
                     median_ms={r["framework"]:r["median_ms"] for r in rows})
        trials.append(trial)
        print(trial,flush=True)
    ratios = [t["ratio"] for t in trials]
    save_json(folder/"summary.json",dict(trials=trials,
              median_paired_ratio=median(ratios) if None not in ratios else None))


if __name__ == "__main__":
    main()
