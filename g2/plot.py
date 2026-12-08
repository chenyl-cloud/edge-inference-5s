"""Render the frozen primary 3-by-3 grid from the scored full-denominator counts."""

import argparse
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cells", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.cells.open() as f:
        rows = {(r["group"], r["mode"]): r for r in csv.DictReader(f)}
    modes = ["full_bf16", "full_hqq4", "bm25_bf16", "bm25_hqq4"]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.15), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.91, bottom=0.23, top=0.78, wspace=0.10)
    for ax, pos in zip(axes, ["front", "middle", "back"]):
        grid = [[rows[(f"cell/{n}/{pos}", mode)] for n in (1024, 2048, 4096)] for mode in modes]
        image = ax.imshow(
            [[float(x["rate"]) for x in line] for line in grid],
            cmap="Blues",
            vmin=0,
            vmax=1,
            aspect="auto",
        )
        for i, line in enumerate(grid):
            for j, x in enumerate(line):
                ax.text(
                    j,
                    i,
                    f"{x['hits']}/{x['n']}",
                    ha="center",
                    va="center",
                    color="white" if float(x["rate"]) > 0.55 else "#142633",
                    fontsize=12,
                )
        ax.set(
            xticks=[0, 1, 2], xticklabels=["1,024", "2,048", "4,096"], title=f"Evidence at {pos}"
        )
        ax.tick_params(length=0, pad=5)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(
        range(4), ["Full  ·  BF16", "Full  ·  INT4", "BM25  ·  BF16", "BM25  ·  INT4"]
    )
    fig.text(
        0.14,
        0.96,
        "Correct answers delivered within five seconds",
        fontsize=16,
        weight="bold",
        va="top",
    )
    fig.text(
        0.52, 0.11, "Full request budget in tokens (input and output)", ha="center", fontsize=10
    )
    fig.text(
        0.14,
        0.025,
        "Each cell counts all eight assigned documents across the two independent panels.",
        fontsize=9,
    )
    cax = fig.add_axes([0.93, 0.23, 0.015, 0.55])
    cb = fig.colorbar(image, cax=cax, ticks=[0, 0.5, 1])
    cb.ax.set_yticklabels(["0%", "50%", "100%"])
    fig.savefig(args.output, dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
