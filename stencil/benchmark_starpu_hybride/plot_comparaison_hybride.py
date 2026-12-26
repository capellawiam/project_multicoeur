import csv
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "results"

sizes = [128, 256, 512, 1024, 2048, 4096]

VERSIONS = {
    "cpu_avx2": "CPU + AVX2 - DMDA",
    "hybride": "CPU + AVX2 + CUDA - DMDA",
    "hybride_eager": "CPU + AVX2 + CUDA - EAGER"
}

with open(OUTPUT / "mesures.csv") as f:
    data = list(csv.DictReader(f))

if len(data) != 90:
    raise ValueError("Le benchmark doit contenir 90 mesures")


def get_values(mode, n, metric):

    values = [
        float(row[metric])
        for row in data
        if row["mode"] == mode
        and int(row["size"]) == n
    ]

    if len(values) != 5:
        raise ValueError(f"Mesures manquantes : {mode}, {n}")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"Mesures invalides : {mode}, {n}")

    return values


def plot_metric(metric, ylabel, title, filename):

    plt.figure(figsize=(11, 6))

    for mode, label in VERSIONS.items():

        means = [
            np.mean(get_values(mode, n, metric))
            for n in sizes
        ]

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
    plt.title(title + "\nSirocco - Tesla K40m")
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
    "Energie CPU + DRAM + GPU (J)",
    "Comparaison des consommations energetiques",
    "energie.png"
)

plot_metric(
    "power",
    "Puissance moyenne (W)",
    "Comparaison des puissances moyennes",
    "puissance.png"
)

plot_metric(
    "efficiency",
    "Efficacite energetique (GFLOP/J)",
    "Comparaison des efficacites energetiques",
    "efficacite.png"
)

plot_metric(
    "energy_gpu",
    "Energie GPU (J)",
    "Comparaison des consommations GPU",
    "energie_gpu.png"
)

plt.figure(figsize=(11, 6))

for mode, label in VERSIONS.items():

    percentages = []

    for n in sizes:

        cpu = np.array(
            get_values(mode, n, "cpu_tasks")
        )

        gpu = np.array(
            get_values(mode, n, "gpu_tasks")
        )

        percentages.append(
            np.mean(100 * gpu / (cpu + gpu))
        )

    plt.plot(
        sizes,
        percentages,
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
plt.ylabel("Pourcentage des taches GPU (%)")
plt.title("Repartition des taches selon l'ordonnanceur")
plt.ylim(-2, 102)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "repartition_taches.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(11, 6))

for mode, label in VERSIONS.items():

    speedups = []

    for n in sizes:

        reference = np.mean(
            get_values("cpu_avx2", n, "time")
        )

        timing = np.mean(
            get_values(mode, n, "time")
        )

        speedups.append(reference / timing)

    plt.plot(
        sizes,
        speedups,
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
plt.ylabel("Speedup")
plt.title("Acceleration par rapport a StarPU CPU + AVX2")
plt.ylim(bottom=0)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "speedup.png",
    dpi=300
)

plt.close()

print("Les huit graphiques ont ete generes.")

