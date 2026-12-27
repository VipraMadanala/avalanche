"""Run from the checkout root with python -m experiments.train_mlp_mnist."""
from experiments import _runtime

import argparse
import ctypes
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np

from avalanche import Tensor, backend as be, nn, no_grad, optim
from avalanche.data.dataloader import DataLoader
from avalanche.data.datasets import load_mnist
from avalanche.utils.metrics_log import MetricsLog
from avalanche.utils.serialization import load, save
from experiments._metadata import metadata, save_json, _machine


@dataclass(frozen=True)
class Plan:
    seed: int = 0
    epochs: int = 20
    optimizer: str = "adam"
    lr: float = .001
    init: str = "he"
    dropout: float = .2
    batch: int = 128


def build(plan):
    """Map (N,28,28) digits to (N,10) logits. Only hidden layers feed ReLU."""
    be.seed(plan.seed)
    be.set_default_dtype(np.float32)
    return nn.Sequential(
        nn.Flatten(), nn.Linear(784, 512, init=plan.init), nn.ReLU(), nn.Dropout(plan.dropout),
        nn.Linear(512, 256, init=plan.init), nn.ReLU(), nn.Dropout(plan.dropout),
        nn.Linear(256, 10, init="xavier"))


def optimizer(plan, net):
    params = net.parameters()
    if plan.optimizer == "sgd":
        return optim.SGD(params, plan.lr)
    if plan.optimizer == "nesterov":
        return optim.SGD(params, plan.lr, momentum=.9, nesterov=True)
    if plan.optimizer == "adamw":
        return optim.AdamW(params, plan.lr, weight_decay=.01)
    if plan.optimizer == "adam":
        return optim.Adam(params, plan.lr, weight_decay=0.)
    raise ValueError("Unknown optimizer")


def partitions():
    """Verify the fixed permutation and recompute both moments from training pixels."""
    root = Path("data")
    info = json.loads((root/"MANIFEST.json").read_text())["mnist"]
    split = json.loads((root/"splits.json").read_text())["mnist"]
    key = (zlib.crc32(b"split"),)
    order = np.random.default_rng(np.random.SeedSequence(12345, spawn_key=key)).permutation(60000)
    if info["seed"] != 12345 or not np.array_equal(order, split["train"] + split["val"]):
        raise ValueError("Unexpected MNIST split")
    with np.load(root/"mnist.npz", allow_pickle=False) as archive:
        raw = archive["x_train"][order[:55000]]
    # Integer moments fit in int64. Avoid allocating a full float64 copy.
    sums = raw.sum(dtype=np.int64)
    squares = sum(np.square(a, dtype=np.int64).sum() for a in np.array_split(raw, 55))
    mean = sums/raw.size/255
    std = np.sqrt(squares/raw.size/255**2 - mean**2)
    np.testing.assert_allclose([mean, std], [info["mean"][0], info["std"][0]], rtol=1e-12)
    del raw
    train, val = load_mnist("train"), load_mnist("val")
    for pair, n in ((train, 55000), (val, 5000)):
        x, y = pair
        if x.shape != (n, 28, 28) or x.dtype != np.float32 or y.dtype != np.int64:
            raise ValueError("Unexpected MNIST dimensions or precision")
    return train, val, dict(info, recomputed_mean=mean, recomputed_std=std,
                            standardized_mean=train[0].mean(dtype=np.float64),
                            standardized_std=train[0].std(dtype=np.float64))


def evaluate(model, data):
    """Return sample-weighted mean NLL, accuracy and ordered class IDs."""
    x, y = data
    predictions = np.empty(len(y), dtype=np.int64)
    total = 0.
    with no_grad():
        model.eval()
        for i in range(0, len(y), 1000):
            batch = slice(i, i+1000)
            z = model(Tensor(x[batch]))
            loss = nn.functional.cross_entropy(z, y[batch]).item()
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite evaluation loss")
            total += loss * len(z)
            predictions[batch] = z.numpy().argmax(1)
    return total/len(y), float((predictions == y).mean()), predictions


def diagnose(z, labels, loss):
    """Decompose first-batch NLL minus log(10) into logit spread and target alignment."""
    scores = z.numpy().astype(np.float64)
    centered = scores - scores.mean(axis=1, keepdims=True)
    spread = np.logaddexp.reduce(centered, axis=1).mean() - np.log(10)
    alignment = centered[np.arange(len(labels)), labels].mean()
    check = np.log(10) + spread - alignment
    np.testing.assert_allclose(loss, check, rtol=1e-6)
    return dict(loss=loss, loss64=check, uniform=np.log(10), spread=spread,
                target_advantage=alignment, logits_std=scores.std(), minimum=scores.min(),
                maximum=scores.max(), first_logits=scores[0].tolist(), first_label=int(labels[0]))


def fit(plan, train, val, folder, resume=False, stop_after=None):
    """Train to an epoch boundary. Only the caller may request test evaluation."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"ckpt.npz"
    model = build(plan)
    loader = DataLoader(*train, plan.batch, shuffle=True)
    opt = optimizer(plan, model)
    scheduler = optim.CosineAnnealingLR(opt, plan.epochs)
    streams = [model[i].rng.bit_generator for i in (3, 6)]
    history, timings, initial = [], [], None
    if resume:
        state = load(path)
        if state["plan"] != asdict(plan):
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        loader.load_state_dict(state["loader"])
        for rng, saved in zip(streams, state["dropout"], strict=True):
            rng.state = saved
        initial, history, timings = state["initial"], state["history"], state["timings"]
        if scheduler.epoch != len(history):
            raise ValueError("Epoch mismatch")
        del state
    elif path.exists():
        raise FileExistsError(path)

    def sync_log():
        temp = folder/"log.tmp"
        temp.write_bytes(b"")
        log = MetricsLog(temp)
        for row in history:
            log.write(*row)
        temp.replace(folder/"log.csv")

    if resume:
        sync_log()
    for epoch in range(len(history)+1, (stop_after or plan.epochs)+1):
        start = perf_counter()
        model.train()
        total, correct, count = 0., 0, 0
        steps = []
        for xb, yb in loader:
            before = perf_counter()
            opt.zero_grad()
            z = model(Tensor(xb))
            loss = nn.functional.cross_entropy(z, yb)
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite training loss at {epoch=} {count=}")
            loss.backward()
            if initial is None:
                initial = diagnose(z, yb, value)
                initial["gradient_norms"] = {k: float(np.linalg.norm(p.grad))
                                             for k, p in model.named_parameters()}
                save_json(folder/"initial.json", initial)
                print(f"Initial loss {value:.6f}, logit std {initial['logits_std']:.5f}", flush=True)
            opt.step()
            steps.append(perf_counter()-before)
            total += value*len(yb)
            correct += int((z.numpy().argmax(1) == yb).sum())
            count += len(yb)
        train_time = perf_counter()-start
        val_loss, val_acc, _ = evaluate(model, val)
        history.append([epoch, total/count, correct/count, val_loss, val_acc,
                        opt.lr, perf_counter()-start])
        timings.append(dict(train_s=train_time, samples=count, steps=len(steps),
                            median_step_s=float(np.median(steps[5:])) if len(steps)>5 else None))
        scheduler.step()
        save(path, dict(plan=asdict(plan), model=model.state_dict(), optimizer=opt.state_dict(),
                        scheduler=scheduler.state_dict(), loader=loader.state_dict(),
                        dropout=[g.state for g in streams], history=history,
                        initial=initial, timings=timings))
        sync_log()
        print(f"Seed {plan.seed} epoch {epoch}/{plan.epochs} {history[-1][-1]:.3f}s "
              f"loss {total/count:.5f} val {val_acc:.4%}", flush=True)
    return model, history, timings


def final_test_evaluation(model, folder, plan, epoch):
    """Consume one test pass. Leave a durable guard even on an interrupted read."""
    if plan != Plan(seed=plan.seed) or plan.seed not in (0, 1, 2) or epoch != 20:
        raise ValueError("Only a completed main run can evaluate test data")
    for p in ("final.json", "test_predictions.npy"):
        if (folder/p).exists():
            raise FileExistsError(p)
    with (folder/"test.started").open("x") as guard:
        guard.write(f"seed {plan.seed}, epoch {epoch}\n")
    x, y = load_mnist("test")
    if len(y) != 10000:
        raise ValueError("Unexpected test size")
    loss, acc, pred = evaluate(model, (x, y))
    with (folder/"predictions.tmp").open("wb") as stream:
        np.save(stream, pred.astype(np.uint8), allow_pickle=False)
    (folder/"predictions.tmp").replace(folder/"test_predictions.npy")
    # Only misclassified rows need additional information for the confusion matrix.
    mistakes = [[int(i), int(y[i])] for i in np.flatnonzero(pred != y)]
    save_json(folder/"final.json", dict(seed=plan.seed, epoch=epoch, test_loss=loss,
                                       test_acc=acc, samples=len(y), mistakes=mistakes))
    print(f"Seed {plan.seed} final test {acc:.4%}", flush=True)

def peak_bytes():
    """Windows process peak working set, including data preparation."""
    if os.name != "nt":
        import sys
        try:
            import resource
            amount = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return amount * (1 if sys.platform == "darwin" else 1024)
        except (ImportError, OSError, AttributeError):
            return None
    try:
        return _peak_windows()
    except (AttributeError, OSError):
        return None


def _peak_windows():
    counters = (ctypes.c_size_t * 12)()
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), counters,
                                                 ctypes.sizeof(counters))
    return counters[1] if ok and ctypes.sizeof(ctypes.c_size_t) == 8 else None


def blas_threads():
    # Query the NumPy wheel's loaded OpenBLAS runtime when its API is available.
    for dll in (Path(np.__file__).parents[1]/"numpy.libs").glob("*openblas*.dll"):
        try:
            return ctypes.CDLL(str(dll)).scipy_openblas_get_num_threads64_()
        except (OSError, AttributeError):
            continue
    return None


def check_timing(info):
    if info.get("ac_status") != 1 or info.get("power_mode") != "Best performance":
        raise RuntimeError("Strict timing requires AC and Best performance")
    if info.get("threads") != 16 or info.get("blas_threads") != 16:
        raise RuntimeError("Strict timing requires AVALANCHE_THREADS=16 and verified OpenBLAS")


def run(plan, folder, resume, *, test=False, strict_timing=False):
    from experiments._outputs import writable

    if (folder/"final.json").exists():
        if not resume:
            raise FileExistsError(folder)
        record = json.loads((folder/"meta.json").read_text())
        if record["config"]["plan"] != asdict(plan) or record["config"]["test"] != test:
            raise ValueError("Existing output configuration differs")
        print(f"Already complete {folder}")
        return
    if (folder/"test.started").exists():
        raise RuntimeError("Test evaluation previously started, inspect artifacts before recovery")
    if resume and not (folder/"meta.json").is_file():
        raise FileNotFoundError(f"No previous run at {folder}. Check --output-root.")
    if test and (plan != Plan(seed=plan.seed) or plan.seed not in (0, 1, 2)):
        raise ValueError("Unapproved test configuration")
    description = dict(plan=asdict(plan), test=test, dtype="float32", eval_batch=1000,
                       architecture=[784,512,256,10], output_init="xavier", bias="zeros",
                       cosine_epochs=plan.epochs, warmup_steps_per_epoch=5,
                       weight_decay=.01 if plan.optimizer=="adamw" else 0.,
                       momentum=.9 if plan.optimizer=="nesterov" else 0.)
    meta = metadata(plan.seed, _runtime.THREADS, description)
    meta.update(blas_threads=blas_threads(), strict_timing=strict_timing)
    print(folder, meta.get("power_mode"), "AC", meta.get("ac_status"),
          "OpenBLAS threads", meta["blas_threads"], flush=True)
    if strict_timing:
        check_timing(meta)
    writable(folder).mkdir(parents=True, exist_ok=resume)
    path = folder/"meta.json"
    if resume and path.exists():
        meta["previous"] = json.loads(path.read_text())
        if meta["previous"]["config"] != description:
            raise ValueError("Incompatible resume configuration")
    save_json(path, meta)
    start = perf_counter()
    try:
        train, val, meta["dataset"] = partitions()
        model, history, timings = fit(plan, train, val, folder,
                                      resume=resume and (folder/"ckpt.npz").exists())
        meta["timings"] = timings
        save(folder/"weights.npz", model.state_dict())
        if test:
            final_test_evaluation(model, folder, plan, len(history))
        else:
            save_json(folder/"final.json", dict(epoch=len(history), val_acc=history[-1][4],
                                               val_loss=history[-1][3]))
    except FloatingPointError as error:
        save_json(folder/"failure.json", dict(error=str(error), seed=plan.seed))
        raise
    finally:
        meta.update(wall_seconds=perf_counter()-start, peak_working_set_bytes=peak_bytes(),
                    end=_machine())
        save_json(path, meta)


def main(argv=None):
    from experiments._outputs import add_root, writable

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=[0,1,2])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict-timing", action="store_true")
    parser.add_argument("--repeat-validation", action="store_true")
    add_root(parser)
    args = parser.parse_args(argv)
    output = writable(args.output_root)/"mlp_mnist"/f"seed{args.seed}"
    if args.repeat_validation:
        output = output.parent/f"repeat{args.seed}"
    run(Plan(seed=args.seed), output, args.resume, test=not args.repeat_validation,
        strict_timing=args.strict_timing)


if __name__ == "__main__":
    main()
