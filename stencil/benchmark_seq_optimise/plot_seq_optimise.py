import re
import csv
import glob
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

results = []


def get_metric(text, name):
    for line in text.splitlines():
        parts = line.strip().strip("|").split("|")
        parts = [p.strip() for p in parts]

        if parts[0] == name:
            return [float(p) for p in parts[1:]]

    raise ValueError(f"Mesure introuvable : {name}")


for filename in sorted(glob.glob("results/*.log")):

    with open(filename) as f:
        text = f.read()

    match = re.search(
        r"^(\d+),(\d+),(\d+),(\d+),(\d+),([\deE.+-]+),(\d+)$",
        text,
        re.MULTILINE
    )

    if match is None:
        print("Fichier invalide :", filename)
        continue

    w, h, iterations, repeat, rep, timing, check = match.groups()

    w = int(w)
    h = int(h)
    iterations = int(iterations)
    timing = float(timing)

    if int(check) != 0:
        print("Erreur de validation :", filename)
        continue

    try:
        energy_cpu = sum(get_metric(text, "Energy [J]"))
        energy_dram = sum(get_metric(text, "Energy DRAM [J]"))

        runtime = np.mean(
            get_metric(text, "Runtime (RDTSC) [s]")
        )
    except ValueError as e:
        print(filename, e)
        continue

    energy = energy_cpu + energy_dram

    if min(timing, runtime, energy) <= 0:
        continue

    flops = 18 * (w - 2) * (h - 2) * iterations

    results.append({
        "size": w,
        "time": timing,
        "gflops": flops / timing / 1e9,
        "energy_cpu": energy_cpu,
        "energy_dram": energy_dram,
        "energy": energy,
        "power": energy / runtime,
        "efficiency": flops / energy / 1e9
    })


if not results:
    raise SystemExit("Aucun resultat valide")


# Sauvegarde des mesures
with open("results/mesures.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)


sizes = sorted(set(r["size"] for r in results))


def plot_metric(key, ylabel, title, filename):

    means = []
    errors = []

    for n in sizes:
        values = [
            r[key] for r in results
            if r["size"] == n
        ]

        means.append(np.mean(values))
        errors.append(
            np.std(values, ddof=1) if len(values) > 1 else 0
        )

    plt.figure(figsize=(9, 6))

    plt.errorbar(
        sizes, means,
        yerr=errors,
        marker="o",
        capsize=5,
        label="Sequentielle optimisee"
    )

    plt.xscale("log", base=2)
    plt.xticks(sizes, [f"{n}x{n}" for n in sizes])

    plt.xlabel("Taille du maillage")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig("results/" + filename, dpi=300)
    plt.close()


plot_metric(
    "time", "Temps (s)",
    "Temps d'execution", "temps.png"
)

plot_metric(
    "gflops", "GFLOP/s",
    "Performance du stencil", "gflops.png"
)

plot_metric(
    "energy", "Energie (J)",
    "Energie CPU + DRAM (application complete)", "energie.png"
)

plot_metric(
    "power", "Puissance (W)",
    "Puissance moyenne de l'application", "puissance.png"
)

plot_metric(
    "efficiency", "GFLOP utiles/J",
    "Efficacite energetique globale", "efficacite.png"
)

print(f"{len(results)} mesures valides")
print("Courbes generees dans results/")
