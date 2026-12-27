"""Plot training, validation and fixed-batch curves from recorded CSV files."""
from experiments import _runtime

import argparse
import csv
import json
from pathlib import Path

from matplotlib.figure import Figure
from experiments import config


def overfit(directory):
    fig = Figure(figsize=(10, 4.3), layout="constrained")
    left, right = fig.subplots(1, 2)
    for seed, color in zip(config.SEEDS, ["#006899", "#b64020", "#137c59"], strict=True):
        folder = directory / f"seed{seed}"
        with (folder / "log.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        end = json.loads((folder / "final.json").read_text(encoding="utf-8"))
        steps = [int(r["epoch"])-1 for r in rows] + [end["updates"]]
        for axis, key in [(left, "loss"), (right, "acc")]:
            values = [float(r["train_"+key]) for r in rows] + [end["final_"+key]]
            axis.plot(steps, values, color=color, label=f"Seed {seed}", lw=1.6)
    left.set(yscale="log", ylabel="Mean cross-entropy")
    left.axhline(.01, ls="--", lw=1, c="#555555", label="Loss threshold")
    right.set(ylabel="Training accuracy", ylim=(0, 1.04))
    for axis in (left, right):
        axis.set_xlabel("Completed Adam updates")
        axis.grid(alpha=.2)
        axis.legend(frameon=False)
    right.set_title("All updates")
    left.set_title("All updates")
    fig.suptitle("Memorization of 64 fixed synthetic examples", weight="bold")
    fig.savefig(directory / "curves.png", dpi=155)


COLORS = ["#006499", "#b34217", "#087e67", "#79469a"]


def epoch_rows(folder):
    with (folder/"log.csv").open(encoding="utf-8") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    final = json.loads((folder/"final.json").read_text())
    if [r["epoch"] for r in rows] != list(range(1, final["epoch"]+1)):
        raise ValueError(f"Incomplete epochs in {folder}")
    return rows


def draw_curves(series, title, path, validation_only=False):
    """Plot logged averages without smoothing, using actual epoch indices."""
    from matplotlib.ticker import MaxNLocator, PercentFormatter
    fig = Figure(figsize=(10.6, 4.7), layout="constrained")
    axes = fig.subplots(1, 2)
    fig.suptitle(title, weight="bold", fontsize=15, color="#142f40")
    for axis, metric, heading in zip(axes, ("loss", "acc"), ("Cross-entropy", "Accuracy")):
        for j, (name, rows) in enumerate(series.items()):
            for part in (["val"] if validation_only else ["train", "val"]):
                label = name if validation_only else name+" · "+("train" if part=="train" else "validation")
                axis.plot([r["epoch"] for r in rows], [r[part+"_"+metric] for r in rows],
                          label=label, color=COLORS[j], lw=1.7, ls="--" if part=="train" else "-",
                          marker=None if part=="train" else "os^D"[j], markersize=3.4)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        axis.set(xlabel="Epoch", title=heading, xlim=(.8,len(rows)+.2))
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y", color="#dbe2e8", linewidth=.7)
    axes[0].set_yscale("log")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    if "Zeros" in series:
        # The chance-level run leaves the other three curves almost coincident.
        zoom = axes[1].inset_axes([.16,.28,.78,.44])
        for j, (name, rows) in enumerate(series.items()):
            if name != "Zeros":
                zoom.plot([r["epoch"] for r in rows], [r["val_acc"] for r in rows],
                          color=COLORS[j], marker="os^D"[j], lw=1.3, markersize=3.4)
        zoom.set(xticks=[1,4,7,10], title="Nonzero initializations")
        zoom.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        zoom.tick_params(labelsize=8)
        zoom.title.set_fontsize(9)
        zoom.grid(axis="y", alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False,
               ncols=min(4 if validation_only else 3, len(handles)), fontsize=9)
    fig.savefig(path, dpi=135)


def main_curves(root):
    series = {f"Seed {s}": epoch_rows(root/f"seed{s}") for s in config.SEEDS}
    draw_curves(series, "MLP on MNIST", root/"curves.png")
    repeat = root/"repeat0"
    if (repeat/"final.json").exists():
        draw_curves({"Seed 0": epoch_rows(repeat)}, "MLP on MNIST · Repeat", repeat/"curves.png")


def ablation_curves(root):
    from experiments.ablations import GROUPS, PLANS
    labels = {"baseline": "Baseline", "sgd": "SGD 0.1", "nesterov": "Nesterov 0.05",
              "adamw": "AdamW", "xavier": "Xavier", "normal": "Normal σ=0.01",
              "zeros": "Zeros", "dropout0": "p = 0.0", "dropout5": "p = 0.5",
              "lr_low": "Adam 0.0001", "lr_high": "Adam 0.01"}
    lines = ["# MNIST validation accuracy", "",
             "Seed 0, epoch 10. The shared baseline uses Adam at 0.001, He hidden weights ",
             "and dropout 0.2. All classifiers use Xavier output weights.", "",
             "| Run | Validation accuracy | Curve |", "|---|---:|---|"]
    logged = {}
    for name in PLANS:
        folder = root/name
        rows = logged[name] = epoch_rows(folder)
        draw_curves({"Seed 0": rows}, "MNIST · "+labels[name], folder/"curves.png")
        lines.append(f"| [{labels[name]}]({name}/log.csv) | {rows[-1]['val_acc']:.2%} "
                     f"| [Curve]({name}/curves.png) |")
    for name, group in GROUPS.items():
        title = name.replace("_", " ").capitalize()
        draw_curves({labels[k]: logged[k] for k in group}, "MNIST validation · "+title,
                    root/f"{name}.png", validation_only=True)
        lines.extend(["", f"![{title}]({name}.png)"])
    (root/"summary.md").write_text("\n".join(s.rstrip() for s in lines)+"\n", encoding="utf8")


def main(argv=None):
    from experiments._outputs import add_root, writable

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--kind", choices=["overfit", "mnist", "ablations"], default="overfit")
    add_root(parser)
    args = parser.parse_args(argv)
    default = {"overfit": "overfit", "mnist": "mlp_mnist", "ablations": "ablations"}
    target = writable(args.directory or args.output_root/default[args.kind])
    {"overfit": overfit, "mnist": main_curves, "ablations": ablation_curves}[args.kind](target)


if __name__ == "__main__":
    main()
