"""Regenerate the repository's training curves from the logged CSVs."""

import csv
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FOLDER = Path(__file__).resolve().parent
COLORS = ("#087e70", "#2d5e9e", "#bb6638")


def read_csv(name):
    with (FOLDER / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot(ax, rows, column, label, color, **kwargs):
    return ax.plot(
        [int(row["step"]) for row in rows],
        [float(row[column]) for row in rows],
        label=label, color=color, **kwargs,
    )


def finish(fig, filename):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce7e8")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Optimizer step")
    fig.savefig(FOLDER / filename, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def shakespeare():
    rows = read_csv("shakespeare-history.csv")
    fig, ax = plt.subplots(figsize=(7.8, 3.6), layout="constrained")
    plot(ax, rows, "train_nll", "Training (250-step mean)", COLORS[0])
    plot(ax, rows, "sampled_validation_nll", "Fixed sampled validation", COLORS[1])
    selected = min(rows, key=lambda row: float(row["sampled_validation_nll"]))
    step = int(selected["step"])
    value = float(selected["sampled_validation_nll"])
    ax.scatter(step, value, color=COLORS[1], zorder=4)
    ax.annotate(f"Selected checkpoint · step {step:,}", (step, value), xytext=(-12, 24),
                textcoords="offset points", ha="right", color=COLORS[1],
                arrowprops={"arrowstyle": "-", "color": COLORS[1]})
    ax.set_ylabel("NLL (nats / character)")
    ax.set_title("Tiny Shakespeare training", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    finish(fig, "shakespeare-loss.png")


def recovery():
    rows = read_csv("recovery-history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), sharex=True, layout="constrained")
    best = min(rows, key=lambda row: float(row["validation_nll"]))
    for color, (name, group) in zip(COLORS, itertools.groupby(rows, key=lambda row: row["trial"])):
        trial = list(group)
        plot(axes[0], trial, "train_nll", name, color)
        plot(axes[1], trial, "validation_nll", name, color)
        if name == best["trial"]:
            x, y = int(best["step"]), float(best["validation_nll"])
            axes[1].scatter(x, y, color=color, zorder=4)
            axes[1].annotate(f"Selected · {x}", (x, y), xytext=(15, 8),
                             textcoords="offset points", color=color)
    axes[0].set_ylabel("NLL (nats / request)")
    axes[0].set_title("Training (25-step mean)", loc="left", fontweight="bold")
    axes[1].set_title("Validation", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8)
    finish(fig, "recovery-loss.png")


if __name__ == "__main__":
    shakespeare()
    recovery()
