import csv
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "results"

with open(OUTPUT / "scalabilite.csv") as f:
    data = list(csv.DictReader(f))

sizes = [512, 1024, 2048]

workers = [1, 2, 4, 6, 8, 12, 16, 24]

blocks = {
    512: 24,
    1024: 24,
    2048: 48
}

results = {}

for n in sizes:

    results[n] = {}

    for p in workers:

        rows = [
            row for row in data
            if int(row["size"]) == n
            and int(row["workers"]) == p
            and int(row["blocks"]) == blocks[n]
        ]

        if len(rows) != 5:
            raise ValueError(
                f"Mesures manquantes : {n}x{n}, {p} workers"
            )

        times = np.array([
            float(row["time"])
            for row in rows
        ])

        gflops = np.array([
            float(row["gflops"])
            for row in rows
        ])

        results[n][p] = {
            "time": np.mean(times),
            "time_std": np.std(times, ddof=1),
            "gflops": np.mean(gflops),
            "gflops_std": np.std(gflops, ddof=1)
        }

    t1 = results[n][1]["time"]

    for p in workers:

        speedup = t1 / results[n][p]["time"]

        results[n][p]["speedup"] = speedup

        results[n][p]["efficiency"] = 100 * speedup / p


def plot_metric(key, ylabel, title, filename, ideal=None):

    plt.figure(figsize=(10, 6))

    for n in sizes:

        values = [
            results[n][p][key]
            for p in workers
        ]

        plt.plot(
            workers,
            values,
            marker="o",
            linewidth=2,
            label=f"{n}x{n} - {blocks[n]} blocs"
        )

    if ideal is not None:

        plt.plot(
            workers,
            ideal,
            linestyle="--",
            color="black",
            label="Ideal theorique"
        )

    plt.xticks(workers)
    plt.xlabel("Nombre de workers CPU")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(OUTPUT / filename, dpi=300)

    plt.close()


plot_metric(
    "time",
    "Temps (s)",
    "StarPU - Temps d'execution",
    "temps.png"
)

plot_metric(
    "gflops",
    "Performance (GFLOP/s)",
    "StarPU - Performance",
    "gflops.png"
)

plot_metric(
    "speedup",
    "Speedup",
    "StarPU - Scalabilite forte",
    "speedup.png",
    ideal=workers
)

plot_metric(
    "efficiency",
    "Efficacite parallele (%)",
    "StarPU - Efficacite parallele",
    "efficacite_parallele.png",
    ideal=[100] * len(workers)
)

with open(OUTPUT / "synthese.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "size",
        "workers",
        "blocks",
        "time",
        "time_std",
        "gflops",
        "gflops_std",
        "speedup",
        "efficiency"
    ])

    for n in sizes:

        for p in workers:

            r = results[n][p]

            writer.writerow([
                n,
                p,
                blocks[n],
                r["time"],
                r["time_std"],
                r["gflops"],
                r["gflops_std"],
                r["speedup"],
                r["efficiency"]
            ])

print("Les quatre graphiques ont ete generes.")
