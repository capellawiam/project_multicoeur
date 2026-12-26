#!/bin/bash

set -euo pipefail

export LC_ALL=C

cd "$(dirname "$0")"

mkdir -p results

echo "size,workers,blocks,rep,time,gflops" > results/granularite.csv

for n in 512 1024 2048
do
    for p in 1 2 4 8 12 16 24
    do
        for b in 24 48 96
        do
            echo "Maillage ${n}x${n} - $p workers - $b blocs"

            STARPU_NCPU=$p STARPU_NCUDA=0 STARPU_NOPENCL=0 \
            ../../stencil_starpu_b${b} \
                --mesh-width "$n" \
                --mesh-height "$n" \
                --initial-mesh random \
                --nb-iterations 20 \
                --nb-repeat 3 \
                > "results/n${n}_p${p}_b${b}.log" 2>&1

            awk -F, -v p="$p" -v b="$b" '
                $1 ~ /^[0-9]+$/ && NF == 7 && $7 == 0 {
                    gflops = 18 * ($1-2) * ($2-2) * $3 / ($6 * 1e9)
                    print $1 "," p "," b "," $5 "," $6 "," gflops
                }
            ' "results/n${n}_p${p}_b${b}.log" \
                >> results/granularite.csv
        done
    done
done

echo "Fin du benchmark de granularite"