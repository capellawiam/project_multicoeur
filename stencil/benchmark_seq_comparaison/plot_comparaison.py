import csv
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = Path(__file__).resolve().parent / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)

sizes = [128, 256, 512, 1024, 2048, 4096]

VERSIONS = {
    "Naive":
        ROOT / "benchmark_naive/results/mesures.csv",

    "Sequentiel optimise":
        ROOT / "benchmark_seq_optimise/results/mesures.csv",

    "AVX2":
        ROOT / "benchmark_avx2/results/mesures.csv",

    "AVX2 + Ping-Pong":
        ROOT / "benchmark_avx2_ping_pong/results/mesures.csv",

    "StarPU - 12 workers":
        ROOT / "benchmark_starpu/comparaison/results/mesures.csv",

    "StarPU + AVX2 - 12 workers":
        ROOT / "benchmark_starpu_avx2/results/mesures.csv"
}

DATA = {}

for label, path in VERSIONS.items():

    with open(path) as f:

        DATA[label] = list(csv.DictReader(f))


def plot_metric(metric, ylabel, title, filename):

    plt.figure(figsize=(12, 7))

    for label, rows in DATA.items():

        means = []

        for n in sizes:

            values = [
                float(row[metric])
                for row in rows
                if int(row["size"]) == n
            ]

            if len(values) != 5:
                raise ValueError(
                    f"Mesures manquantes : {label}, {n}x{n}"
                )

            means.append(np.mean(values))

        plt.plot(
            sizes,
            means,
            marker="o",
            linewidth=2,
            label=label
        )

    plt.xscale("log", base=2)

    plt.xticks(
        sizes,
        [f"{n}x{n}" for n in sizes]
    )

    plt.xlabel("Taille du maillage")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(OUTPUT / filename, dpi=300)

    plt.close()


plot_metric(
    "time",
    "Temps (s)",
    "Comparaison des temps d'execution",
    "temps.png"
)

plot_metric(
    "gflops",
    "Performance (GFLOP/s)",
    "Comparaison des performances",
    "gflops.png"
)

plot_metric(
    "energy",
    "Energie (J)",
    "Comparaison des consommations energetiques",
    "energie.png"
)

plot_metric(
    "power",
    "Puissance (W)",
    "Comparaison des puissances moyennes",
    "puissance.png"
)

plot_metric(
    "efficiency",
    "Efficacite energetique (GFLOP/J)",
    "Comparaison des efficacites energetiques",
    "efficacite.png"
)

print("Les cinq graphiques de comparaison ont ete generes.")