"""Headless plot export from solver CSVs, independent of the Julia GUI backend."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    curves = pd.read_csv(args.directory / "convergence.csv")
    runs = pd.read_csv(args.directory / "runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for algorithm, data in curves.groupby("algorithm"):
        grouped = data.groupby("evaluation").best_distance.agg(["mean", "std"])
        axes[0].plot(grouped.index, grouped["mean"], label=algorithm.upper())
        axes[0].fill_between(grouped.index, grouped["mean"] - grouped["std"],
                             grouped["mean"] + grouped["std"], alpha=0.15)
    axes[0].set_xlabel("Objective evaluations")
    axes[0].set_ylabel("Best tour distance: mean ± SD")
    axes[0].legend()
    runs.groupby("algorithm").seconds.mean().plot.bar(ax=axes[1], rot=0)
    axes[1].set_ylabel("Mean seconds (compile warmup excluded)")
    fig.suptitle("30 synthetic Euclidean cities; 10 seeds; 5,000 evaluations/run")
    fig.tight_layout(); fig.savefig(args.directory / "comparison.png", dpi=150); plt.close(fig)


if __name__ == "__main__": main()
