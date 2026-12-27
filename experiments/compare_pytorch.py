"""CPU validation reference. Reads only the training archive members and validation logs."""
from experiments import _runtime

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from avalanche import Tensor, nn, no_grad
from avalanche.data.dataloader import DataLoader
from experiments._metadata import _machine, metadata, save_json
from experiments._outputs import writable
from experiments.train_mlp_mnist import Plan, blas_threads, build, partitions, peak_bytes

ROOT = Path("results/mlp_mnist")
SEEDS = (0, 1, 2)


def configure_torch():
    import torch
    if _runtime.THREADS is not None:
        torch.set_num_threads(_runtime.THREADS)
    return torch


def reference(source):
    """Copy the six fresh parameters. Each mask follows its own unadvanced NumPy stream."""
    import torch

    class Mask(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.p, self.rng = layer.p, layer.rng

        def forward(self, x):
            if not self.training:
                return x
            keep = (self.rng.random(tuple(x.shape)) >= self.p).astype(np.float32)
            return x * torch.from_numpy(keep / (1-self.p))

    def linear(index):
        layer = source[index]
        out = torch.nn.Linear(*layer.weight.shape, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            out.weight.copy_(torch.from_numpy(layer.weight.numpy().T))
            out.bias.copy_(torch.from_numpy(layer.bias.numpy()))
        return out

    return torch.nn.Sequential(torch.nn.Flatten(), linear(1), torch.nn.ReLU(), Mask(source[3]),
                               linear(4), torch.nn.ReLU(), Mask(source[6]), linear(7))


def archive(seed):
    folder = ROOT/f"seed{seed}"
    with (folder/"log.csv").open(encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    if [int(r["epoch"]) for r in rows] != list(range(1,21)):
        raise ValueError("Incomplete training history")
    return (json.loads((folder/"initial.json").read_text()),
            [float(r["lr"]) for r in rows], float(rows[-1]["val_acc"]))


def check_initial(a, b, loss_a, loss_b, label, record):
    # Float32 GEMM and reduction ordering differ. The absolute floor covers near-zero logits.
    if label != record["first_label"] or a.shape != (128,10) or a.shape != b.shape:
        raise AssertionError("Wrong first batch")
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=2e-5, equal_nan=False)
    for z in (a,b):
        np.testing.assert_allclose(z[0], record["first_logits"], rtol=1e-5, atol=2e-5,
                                   equal_nan=False)
    np.testing.assert_allclose([loss_a,loss_b], record["loss"], rtol=1e-6, atol=1e-6,
                               equal_nan=False)
    np.testing.assert_allclose(loss_a, loss_b, rtol=1e-6, atol=1e-6, equal_nan=False)


def preflight(seed, train, torch):
    torch.manual_seed(seed)
    model = build(Plan(seed=seed))
    x, y = next(iter(DataLoader(*train, 128, shuffle=True)))
    with no_grad():
        a = model(Tensor(x))
        la = nn.CrossEntropyLoss()(a,y).item()
    with torch.no_grad():
        b = reference(build(Plan(seed=seed)))(torch.from_numpy(x))
        lb = torch.nn.functional.cross_entropy(b, torch.from_numpy(y)).item()
    z, t = a.numpy(), b.numpy()
    record = archive(seed)[0]
    check_initial(z, t, la, lb, int(y[0]), record)
    return dict(seed=seed, avalanche_loss=la, torch_loss=lb, archived_loss=record["loss"],
                torch_first_logits=t[0].tolist(), first_label=int(y[0]),
                max_abs_logits=float(np.abs(z-t).max()),
                max_abs_archived_row=float(np.abs(t[0]-record["first_logits"]).max()))


def validation(model, val, torch):
    model.eval()
    total, correct = 0., 0
    x,y = val
    with torch.no_grad():
        for i in range(0,len(y),1000):
            labels = torch.from_numpy(y[i:i+1000])
            z = model(torch.from_numpy(x[i:i+1000]))
            total += len(labels)*torch.nn.functional.cross_entropy(z, labels).item()
            correct += (z.argmax(1)==labels).sum().item()
    return total/len(y), correct/len(y)


def train_reference(seed, train, val, folder, torch):
    # Rebuild after all preflights so no random draws from verification carry over.
    start = perf_counter()
    torch.manual_seed(seed)
    model = reference(build(Plan(seed=seed)))
    loader = DataLoader(*train, 128, shuffle=True)
    _, rates, archived = archive(seed)
    opt = torch.optim.Adam(model.parameters(), lr=rates[0], betas=(.9,.999),
                           eps=1e-8, weight_decay=0.)
    rows = []
    with (folder/f"seed{seed}.csv").open("x", newline="", encoding="utf8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["epoch","train_loss","train_acc","val_loss","val_acc","lr","epoch_time_s"])
        for epoch, rate in enumerate(rates, 1):
            before = perf_counter()
            opt.param_groups[0]["lr"] = rate
            model.train()
            total, correct, seen = 0., 0, 0
            for x,y in loader:
                labels = torch.from_numpy(y)
                opt.zero_grad(set_to_none=True)
                z = model(torch.from_numpy(x))
                loss = torch.nn.functional.cross_entropy(z,labels)
                loss.backward()
                opt.step()
                total += loss.item()*len(y)
                correct += (z.detach().argmax(1)==labels).sum().item()
                seen += len(y)
            val_loss, val_acc = validation(model,val,torch)
            seconds = perf_counter()-before
            if seen != 55000 or len(y) != 88 or not np.isfinite(total+val_loss):
                raise RuntimeError("Unexpected training count or loss")
            row = [epoch,total/seen,correct/seen,val_loss,val_acc,rate,seconds]
            rows.append(row)
            writer.writerow(row)
            file.flush()
            print(f"Seed {seed} epoch {epoch}: {seconds:.2f}s validation {val_acc:.2%}", flush=True)
    state = [loader.rng, model[3].rng, model[6].rng]
    stream_hashes = [rng_hash(g.bit_generator.state) for g in state]
    return dict(seed=seed, avalanche_validation=archived, torch_validation=val_acc,
                gap_pp=100*(archived-val_acc), wall_s=perf_counter()-start,
                final_stream_hashes=stream_hashes), rows


def rng_hash(state):
    return hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()


def plot(folder, curves):
    from experiments.plot_curves import draw_curves
    keys = ["epoch","train_loss","train_acc","val_loss","val_acc","lr","epoch_time_s"]
    series = {f"Seed {s}": [dict(zip(keys,r,strict=True)) for r in rows]
              for s,rows in enumerate(curves)}
    draw_curves(series, "PyTorch CPU reference on MNIST", folder/"curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    folder = writable(args.output)
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    torch = configure_torch()
    info = metadata(list(SEEDS), _runtime.THREADS,
                    dict(batch=128, final_batch=88, eval_batch=1000, epochs=20, dtype="float32",
                         architecture=[784,512,256,10], dropout=.2, optimizer="Adam",
                         betas=[.9,.999], epsilon=1e-8, weight_decay=0., device="cpu"))
    info.update(torch=torch.__version__, torch_threads=torch.get_num_threads(),
                blas_threads=blas_threads(), interop_threads=torch.get_num_interop_threads())
    train, val, data = partitions()
    keys = ("seed","split_sha256","mean","std","sha256")
    for seed in SEEDS:
        recorded = json.loads((ROOT/f"seed{seed}/meta.json").read_text())["dataset"]
        if any(data[k]!=recorded[k] for k in keys):
            raise ValueError("Cache or preprocessing differs from archived training inputs")
    info["dataset"] = {k:data[k] for k in keys}
    initial = [preflight(s,train,torch) for s in SEEDS]
    save_json(folder/"initial.json",initial)
    print("Preflight passed", [(i["seed"],i["max_abs_logits"]) for i in initial], flush=True)
    runs, curves = [], []
    for s in SEEDS:
        record, rows = train_reference(s,train,val,folder,torch)
        runs.append(record)
        curves.append(rows)
    info.update(wall_seconds=perf_counter()-start, peak_working_set_bytes=peak_bytes(), end=_machine())
    plot(folder,curves)
    a = mean(r["avalanche_validation"] for r in runs)
    b = mean(r["torch_validation"] for r in runs)
    save_json(folder/"summary.json",dict(meta=info,runs=runs,avalanche_mean=a,
                                         torch_mean=b,gap_pp=100*(a-b)))
    print("Validation means and gap (pp)", a,b,100*(a-b))


if __name__ == "__main__":
    main()
