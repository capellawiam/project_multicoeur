#!/bin/bash

set -euo pipefail

export LC_ALL=C

cd "$(dirname "$0")"

mkdir -p results

echo "workers,mesh_width,mesh_height,nb_iterations,nb_repeat,rep,timing,check_status" \
    > results/scalabilite.csv

for n in 512 1024 2048
do
    for p in 1 2 4 6 8 12 16 24
    do
        echo "Maillage ${n}x${n} - $p workers"

        STARPU_NCPU=$p STARPU_NCUDA=0 STARPU_NOPENCL=0 \
        ../stencil_starpu \
            --mesh-width "$n" \
            --mesh-height "$n" \
            --initial-mesh random \
            --nb-iterations 100 \
            --nb-repeat 5 \
        > "results/n${n}_p${p}.log" 2>&1

        awk -F, -v p="$p" \
            '$1 ~ /^[0-9]+$/ && NF == 7 {
                print p "," $0
            }' "results/n${n}_p${p}.log" \
            >> results/scalabilite.csv
    done
done

echo "Fin des benchmarks"
