import csv
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "results"

with open(OUTPUT / "granularite.csv") as f:
    data = list(csv.DictReader(f))

sizes = [512, 1024, 2048]
workers = [1, 2, 4, 8, 12, 16, 24]
blocks = [24, 48, 96]

colors = ["tab:blue", "tab:orange", "tab:green"]

x = np.arange(len(workers))
width = 0.25

for n in sizes:

    plt.figure(figsize=(12, 6))

    for i, b in enumerate(blocks):

        means = []

        for p in workers:

            values = [
                float(row["gflops"])
                for row in data
                if int(row["size"]) == n
                and int(row["workers"]) == p
                and int(row["blocks"]) == b
            ]

            if len(values) != 3:
                raise ValueError(
                    f"Mesures manquantes : {n}x{n}, "
                    f"{p} workers, {b} blocs"
                )

            means.append(np.mean(values))

        plt.bar(
            x + (i - 1) * width,
            means,
            width=width,
            color=colors[i],
            label=f"{b} blocs"
        )

    plt.xticks(x, workers)
    plt.xlabel("Nombre de workers CPU")
    plt.ylabel("Performance (GFLOP/s)")
    plt.title(f"StarPU - Granularite - Maillage {n}x{n}")
    plt.grid(axis="y", alpha=0.25)
    plt.gca().set_axisbelow(True)
    plt.ylim(bottom=0)
    plt.legend(title="Nombre de blocs")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"granularite_{n}.png",
        dpi=300
    )

    plt.close()

print("Les trois graphiques ont ete generes.")
