import csv
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "results"

with open(OUTPUT / "scalabilite.csv") as f:
    data = list(csv.DictReader(f))

sizes = sorted({
    int(row["mesh_width"])
    for row in data
})

workers = sorted({
    int(row["workers"])
    for row in data
})

results = {}

for n in sizes:

    results[n] = {}

    for p in workers:

        rows = [
            row for row in data
            if int(row["mesh_width"]) == n
            and int(row["workers"]) == p
            and int(row["check_status"]) == 0
        ]

        if len(rows) != 5:
            raise ValueError(
                f"Nombre de mesures incorrect : {n}x{n}, {p} workers"
            )

        times = np.array([
            float(row["timing"])
            for row in rows
        ])

        iterations = int(rows[0]["nb_iterations"])

        flops = 18 * (n - 2) * (n - 2) * iterations

        gflops = flops / times / 1e9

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

        if key in ("time", "gflops"):

            errors = [
                results[n][p][key + "_std"]
                for p in workers
            ]

            plt.errorbar(
                workers,
                values,
                yerr=errors,
                marker="o",
                linewidth=2,
                capsize=5,
                label=f"{n}x{n}"
            )

        else:

            plt.plot(
                workers,
                values,
                marker="o",
                linewidth=2,
                label=f"{n}x{n}"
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
    plt.grid(True, alpha=0.3)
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
    "GFLOP/s",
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
                r["time"],
                r["time_std"],
                r["gflops"],
                r["gflops_std"],
                r["speedup"],
                r["efficiency"]
            ])

print("Les quatre graphiques ont ete generes.")
print("Fichier synthese.csv genere.")
