"""Memorize 64 fixed synthetic examples without reading any dataset cache."""

from experiments import _runtime
from experiments._outputs import writable

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from avalanche import Tensor, backend as be, nn, no_grad, optim
from avalanche.utils.metrics_log import MetricsLog
from avalanche.utils.serialization import save, load
from experiments import config
from experiments._metadata import metadata, save_json, _machine

PLAN = dict(samples=64, features=16, hidden=64, classes=10, data_seed=12345,
            optimizer="Adam", lr=.01, dtype="float32", steps=300, loss_limit=.01)


def train(seed, directory=None, steps=PLAN["steps"], resume=False):
    """One full batch per epoch. Each logged point precedes its corresponding update."""
    be.seed(seed)
    rng = np.random.default_rng(PLAN["data_seed"])
    x = Tensor(rng.standard_normal((PLAN["samples"], PLAN["features"]), dtype=np.float32))
    y = rng.integers(PLAN["classes"], size=len(x))
    net = nn.Sequential(nn.Linear(PLAN["features"], PLAN["hidden"]), nn.ReLU(),
                        nn.Linear(PLAN["hidden"], PLAN["classes"], init="xavier"))
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(net.parameters(), lr=PLAN["lr"])
    history = []
    if resume:
        state = load(directory / "ckpt.npz")
        if state["seed"] != seed or state["plan"] != PLAN:
            raise ValueError("Checkpoint configuration mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        history = state["history"]

    def evaluate(epoch):
        scores = net(x)
        loss = loss_fn(scores, y)
        if not np.isfinite(loss.item()):
            if directory:
                save_json(directory / "failure.json", dict(epoch=epoch, loss=str(loss.item())))
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        return loss, float((scores.numpy().argmax(1) == y).mean())

    for epoch in range(len(history)+1, steps+1):
        start = perf_counter()
        opt.zero_grad()
        loss, acc = evaluate(epoch)
        loss.backward()
        opt.step()
        history.append([epoch, loss.item(), acc, None, None, opt.lr, perf_counter()-start])
        if directory:
            save(directory / "ckpt.npz", dict(seed=seed, plan=PLAN, model=net.state_dict(),
                                             optimizer=opt.state_dict(), history=history,
                                             rng=rng.bit_generator.state))
    with no_grad():
        net.eval()
        final, acc = evaluate(steps+1)
    result = dict(initial_loss=history[0][1], final_loss=final.item(), final_acc=acc,
                  updates=len(history))
    return result, net.state_dict(), history


def run(output, resume):
    writable(output).mkdir(parents=True, exist_ok=resume)
    # Capture source state before the first run creates any untracked evidence.
    records = {s: metadata(s, _runtime.THREADS, PLAN) for s in config.SEEDS}
    for seed, meta in records.items():
        directory = output / f"seed{seed}"
        if (directory / "final.json").exists():
            continue
        restart = resume and (directory / "ckpt.npz").exists()
        path = directory / "meta.json"
        if restart:
            prior = json.loads(path.read_text(encoding="utf-8"))
            meta["previous"] = prior
        meta.update(_machine())
        save_json(path, meta)
        start = perf_counter()
        result, weights, history = train(seed, directory, resume=restart)
        meta.update(wall_seconds=perf_counter()-start, end=_machine())
        save_json(path, meta)
        # Rebuild the CSV from the atomic history to avoid duplicate rows on resume.
        temp = directory / "metrics.tmp"
        temp.write_bytes(b"")
        log = MetricsLog(temp)
        for row in history:
            log.write(*row)
        temp.replace(directory / "log.csv")
        save(directory / "weights.npz", weights)
        save_json(directory / "final.json", result)
        print(seed, result)
        if result["final_loss"] >= PLAN["loss_limit"]:
            raise RuntimeError("Overfit gate missed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.output, args.resume)
