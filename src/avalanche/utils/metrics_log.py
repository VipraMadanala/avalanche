"""Append epoch summaries with a stable CSV schema."""

import csv
from pathlib import Path


class MetricsLog:
    fields = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time_s")

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time_s):
        """Record one epoch. Leave validation fields empty for training-only runs."""
        with self.path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            if not stream.tell():
                writer.writerow(self.fields)
            writer.writerow((epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time_s))
