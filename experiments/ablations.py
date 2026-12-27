"""Validation-only MNIST contrasts, sharing a ten-epoch baseline."""

if __name__ == "__main__":
    from experiments import _runtime

import argparse
from dataclasses import replace

from experiments.train_mlp_mnist import Plan, run


BASE = Plan(epochs=10)
PLANS = {
    "baseline": BASE,
    "sgd": replace(BASE, optimizer="sgd", lr=.1),
    "nesterov": replace(BASE, optimizer="nesterov", lr=.05),
    "adamw": replace(BASE, optimizer="adamw"),
    "xavier": replace(BASE, init="xavier"),
    "normal": replace(BASE, init="normal"),
    "zeros": replace(BASE, init="zeros"),
    "dropout0": replace(BASE, dropout=0.),
    "dropout5": replace(BASE, dropout=.5),
    "lr_low": replace(BASE, lr=.0001),
    "lr_high": replace(BASE, lr=.01),
}
GROUPS = {
    "optimizer": ("baseline", "sgd", "nesterov", "adamw"),
    "initialization": ("baseline", "xavier", "normal", "zeros"),
    "dropout": ("baseline", "dropout0", "dropout5"),
    "learning_rate": ("baseline", "lr_low", "lr_high"),
}


def main(argv=None):
    from experiments._outputs import add_root, writable

    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=PLANS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict-timing", action="store_true")
    add_root(parser)
    args = parser.parse_args(argv)
    run(PLANS[args.name], writable(args.output_root)/"ablations"/args.name, args.resume,
        strict_timing=args.strict_timing)


if __name__ == "__main__":
    main()
