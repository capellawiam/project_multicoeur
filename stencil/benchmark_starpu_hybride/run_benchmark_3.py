import os
import csv
import re
import math
import time
import json
import ctypes
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
BINARY = ROOT.parent / "stencil_starpu_hybride"

OUTPUT.mkdir(parents=True, exist_ok=True)

sizes = [128, 256, 512, 1024, 2048, 4096]

modes = {
    "cpu_avx2": 0,
    "hybride": 1,
    "hybride_eager": 1
}

nvml = ctypes.CDLL("libnvidia-ml.so.1")


def check_nvml(status):
    if status != 0:
        raise RuntimeError(f"Erreur NVML : {status}")


check_nvml(nvml.nvmlInit_v2())

device = ctypes.c_void_p()

check_nvml(
    nvml.nvmlDeviceGetHandleByIndex_v2(
        ctypes.c_uint(0),
        ctypes.byref(device)
    )
)

gpu_uuid = subprocess.check_output(
    [
        "nvidia-smi",
        "-i", "0",
        "--query-gpu=uuid",
        "--format=csv,noheader"
    ],
    text=True
).strip()


def gpu_power():
    power = ctypes.c_uint()

    check_nvml(
        nvml.nvmlDeviceGetPowerUsage(
            device,
            ctypes.byref(power)
        )
    )

    return power.value / 1000.0


def sample():
    return time.monotonic(), gpu_power()


def extract_metric(text, name):
    for line in text.splitlines():

        if not line.strip().startswith("|"):
            continue

        columns = [
            x.strip()
            for x in line.strip().strip("|").split("|")
        ]

        if columns[0] == name and len(columns) == 3:

            values = [float(x) for x in columns[1:]]

            if not all(math.isfinite(x) for x in values):
                raise ValueError(f"Metrique invalide : {name}")

            return values

    raise ValueError(f"Metrique introuvable : {name}")


def environment(n, gpu, calibrate, mode):

    env = os.environ.copy()

    env.update({
        "LC_ALL": "C",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": gpu_uuid,
        "STARPU_NCPU": "12",
        "STARPU_NCUDA": str(gpu),
        "STARPU_NOPENCL": "0",
        "STARPU_SCHED": "eager" if mode == "hybride_eager" else "dmda",
        "STARPU_HISTORY_MAX_ERROR": "500",
        "STARPU_CALIBRATE": "0" if mode == "hybride_eager" else str(calibrate),
        "STENCIL_BLOCKS": "24" if n <= 1024 else "48"
    })

    return env


def arguments(n, iterations):

    return [
        str(BINARY),
        "--mesh-width", str(n),
        "--mesh-height", str(n),
        "--initial-mesh", "random",
        "--nb-iterations", str(iterations),
        "--nb-repeat", "1"
    ]


def extract_result(text, n, iterations, gpu):

    rows = []

    for line in text.splitlines():

        if re.match(r"^\d+,", line):

            columns = line.split(",")

            if len(columns) == 7:
                rows.append(columns)

    if len(rows) != 1:
        raise ValueError("Nombre de resultats incorrect")

    row = rows[0]

    if (
        int(row[0]) != n
        or int(row[1]) != n
        or int(row[2]) != iterations
        or int(row[3]) != 1
        or int(row[6]) != 0
    ):
        raise ValueError("Resultat du stencil invalide")

    timing = float(row[5])

    if not math.isfinite(timing) or timing <= 0:
        raise ValueError("Temps invalide")

    workers = re.search(
        r"HYBRID_WORKERS CPU=(\d+) CUDA=(\d+)",
        text
    )

    tasks = re.search(
        r"HYBRID_TASKS CPU=(\d+) CUDA=(\d+)",
        text
    )

    if workers is None or tasks is None:
        raise ValueError("Statistiques StarPU introuvables")

    if int(workers[1]) != 12 or int(workers[2]) != gpu:
        raise ValueError("Nombre de workers incorrect")

    cpu_tasks = int(tasks[1])
    gpu_tasks = int(tasks[2])

    blocks = 24 if n <= 1024 else 48

    if cpu_tasks + gpu_tasks != blocks * iterations:
        raise ValueError("Nombre de taches incorrect")

    if gpu == 0 and gpu_tasks != 0:
        raise ValueError("GPU actif dans le benchmark CPU")

    return timing, cpu_tasks, gpu_tasks


def warmup(n, mode, gpu):

    path = OUTPUT / f"warmup_{mode}_n{n}.log"

    if path.exists():

        try:
            extract_result(path.read_text(), n, 20, gpu)
            return
        except ValueError:
            pass

    print(f"Calibration {mode} - {n}x{n}", flush=True)

    result = subprocess.run(
        arguments(n, 20),
        env=environment(n, gpu, 1, mode),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True
    )

    path.write_text(result.stdout)

    extract_result(result.stdout, n, 20, gpu)


def measure(n, r, mode, gpu):

    name = f"{mode}_n{n}_r{r}"

    logfile = OUTPUT / f"{name}.log"

    jsonfile = OUTPUT / f"{name}.json"

    samplesfile = OUTPUT / f"{name}_power.csv"

    if (
        jsonfile.exists()
        and logfile.exists()
        and samplesfile.exists()
    ):
        extract_result(logfile.read_text(), n, 100, gpu)

        print(f"Deja termine : {name}", flush=True)

        return json.loads(jsonfile.read_text())

    print(f"Mesure {name}", flush=True)

    command = [
        "likwid-perfctr",
        "-c", "0,1",
        "-g", "ENERGY"
    ] + arguments(n, 100)

    samples = [sample()]

    with open(logfile, "w") as log:

        process = subprocess.Popen(
            command,
            env=environment(n, gpu, 0, mode),
            stdout=log,
            stderr=subprocess.STDOUT
        )

        try:

            while True:

                try:
                    process.wait(timeout=0.05)
                    break

                except subprocess.TimeoutExpired:
                    samples.append(sample())

            samples.append(sample())

            if process.returncode != 0:
                raise RuntimeError(f"Echec : {logfile}")

        finally:

            if process.poll() is None:
                process.terminate()
                process.wait()

    with open(samplesfile, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["time", "power"])

        t0 = samples[0][0]

        for t, power in samples:
            writer.writerow([t - t0, power])

    gpu_energy = sum(
        (t2 - t1) * (p1 + p2) / 2.0
        for (t1, p1), (t2, p2)
        in zip(samples, samples[1:])
    )

    gpu_runtime = samples[-1][0] - samples[0][0]

    text = logfile.read_text()

    timing, cpu_tasks, gpu_tasks = extract_result(
        text, n, 100, gpu
    )

    energy_cpu = sum(
        extract_metric(text, "Energy [J]")
    )

    energy_dram = sum(
        extract_metric(text, "Energy DRAM [J]")
    )

    runtimes = extract_metric(
        text, "Runtime (RDTSC) [s]"
    )

    runtime = sum(runtimes) / len(runtimes)

    energy = energy_cpu + energy_dram + gpu_energy

    if runtime <= 0 or gpu_runtime <= 0 or energy <= 0:
        raise ValueError("Mesure energetique invalide")

    flops = 18 * (n - 2) * (n - 2) * 100

    power = (
        (energy_cpu + energy_dram) / runtime
        + gpu_energy / gpu_runtime
    )

    result = {
        "mode": mode,
        "size": n,
        "rep": r,
        "time": timing,
        "gflops": flops / timing / 1e9,
        "energy_cpu": energy_cpu,
        "energy_dram": energy_dram,
        "energy_gpu": gpu_energy,
        "energy": energy,
        "power": power,
        "efficiency": flops / 1e9 / energy,
        "cpu_tasks": cpu_tasks,
        "gpu_tasks": gpu_tasks,
        "gpu_samples": len(samples),
        "gpu_runtime": gpu_runtime
    }

    temporary = jsonfile.with_suffix(".partial")

    temporary.write_text(json.dumps(result))

    temporary.replace(jsonfile)

    print(
        f"CPU tasks={cpu_tasks} "
        f"GPU tasks={gpu_tasks} "
        f"Energy={energy:.3f} J "
        f"GFLOP/s={result['gflops']:.3f}",
        flush=True
    )

    return result


data = []

try:

    for n in sizes:

        for mode, gpu in modes.items():
            warmup(n, mode, gpu)

        for r in range(1, 6):

            for mode, gpu in modes.items():

                data.append(
                    measure(n, r, mode, gpu)
                )

                with open(
                    OUTPUT / "mesures.csv",
                    "w",
                    newline=""
                ) as f:

                    writer = csv.DictWriter(
                        f,
                        fieldnames=list(data[0].keys())
                    )

                    writer.writeheader()

                    writer.writerows(data)

finally:

    nvml.nvmlShutdown()

print("Benchmark termine.")
