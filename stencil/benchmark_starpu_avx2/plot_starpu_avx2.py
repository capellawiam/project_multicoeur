import csv
import re
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "results"

sizes = [128, 256, 512, 1024, 2048, 4096]


def extract_metric(text, name):

    for line in text.splitlines():

        if not line.strip().startswith("|"):
            continue

        columns = [
            value.strip()
            for value in line.strip().strip("|").split("|")
        ]

        if columns[0] == name and len(columns) == 3:

            values = [
                float(value)
                for value in columns[1:]
            ]

            if not np.all(np.isfinite(values)):
                raise ValueError(f"Mesure invalide : {name}")

            return values

    raise ValueError(f"Metrique introuvable : {name}")


data = []

for n in sizes:

    for r in range(1, 6):

        path = OUTPUT / f"n{n}_r{r}.log"

        text = path.read_text()

        rows = []

        for line in text.splitlines():

            if re.match(r"^\d+,", line):

                columns = line.split(",")

                if len(columns) == 7:
                    rows.append(columns)

        if len(rows) != 1:
            raise ValueError(f"Mesures invalides : {path}")

        row = rows[0]

        width = int(row[0])
        height = int(row[1])
        iterations = int(row[2])
        repetitions = int(row[3])
        timing = float(row[5])
        check_status = int(row[6])

        if check_status != 0:
            raise ValueError(f"Erreur de verification : {path}")

        if width != n or height != n:
            raise ValueError(f"Dimensions incorrectes : {path}")

        if iterations != 100 or repetitions != 1:
            raise ValueError(f"Configuration incorrecte : {path}")

        energy_cpu = sum(
            extract_metric(text, "Energy [J]")
        )

        energy_dram = sum(
            extract_metric(text, "Energy DRAM [J]")
        )

        runtime = np.mean(
            extract_metric(text, "Runtime (RDTSC) [s]")
        )

        energy = energy_cpu + energy_dram

        flops = 18 * (width - 2) * (height - 2) * iterations

        if not np.isfinite(timing) or timing <= 0:
            raise ValueError(f"Temps invalide : {path}")

        if runtime <= 0 or energy <= 0:
            raise ValueError(f"Mesure invalide : {path}")

        gflops = flops / timing / 1e9

        power = energy / runtime

        efficiency = flops / 1e9 / energy

        data.append({
            "size": n,
            "time": timing,
            "gflops": gflops,
            "energy_cpu": energy_cpu,
            "energy_dram": energy_dram,
            "energy": energy,
            "power": power,
            "efficiency": efficiency
        })


with open(OUTPUT / "mesures.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "size",
            "time",
            "gflops",
            "energy_cpu",
            "energy_dram",
            "energy",
            "power",
            "efficiency"
        ]
    )

    writer.writeheader()
    writer.writerows(data)


def plot_metric(metric, ylabel, title, filename):

    means = []

    for n in sizes:

        values = [
            row[metric]
            for row in data
            if row["size"] == n
        ]

        means.append(np.mean(values))

    plt.figure(figsize=(10, 6))

    plt.plot(
        sizes,
        means,
        marker="o",
        linewidth=2,
        label="StarPU + AVX2 - 12 workers"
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
    "StarPU + AVX2 - Temps d'execution",
    "temps.png"
)

plot_metric(
    "gflops",
    "Performance (GFLOP/s)",
    "StarPU + AVX2 - Performance",
    "gflops.png"
)

plot_metric(
    "energy",
    "Energie (J)",
    "StarPU + AVX2 - Consommation energetique",
    "energie.png"
)

plot_metric(
    "power",
    "Puissance (W)",
    "StarPU + AVX2 - Puissance moyenne",
    "puissance.png"
)

plot_metric(
    "efficiency",
    "Efficacite energetique (GFLOP/J)",
    "StarPU + AVX2 - Efficacite energetique",
    "efficacite.png"
)

print("Les cinq graphiques StarPU + AVX2 ont ete generes.")
