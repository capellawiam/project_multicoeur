#!/bin/bash

export LC_ALL=C

cd "$(dirname "$0")"
mkdir -p results

for n in 128 256 512 1024 2048 4096
do
    for r in 1 2 3 4 5
    do
        echo "Maillage ${n}x${n} - repetition ${r}/5"

        likwid-perfctr -c 0,1 -g ENERGY \
            taskset -c 0 ../stencil_avx2_ping_pong \
            --mesh-width "$n" \
            --mesh-height "$n" \
            --initial-mesh random \
            --nb-iterations 100 \
            --nb-repeat 1 \
            > "results/n${n}_r${r}.log" 2>&1
    done
done

echo "Fin des benchmarks"
