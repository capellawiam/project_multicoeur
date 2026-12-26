#!/bin/bash

set -euo pipefail

export LC_ALL=C

cd "$(dirname "$0")"

mkdir -p results

for n in 128 256 512 1024 2048 4096
do
    if [ "$n" -le 1024 ]
    then
        b=24
    else
        b=48
    fi

    for r in 1 2 3 4 5
    do
        log="results/n${n}_r${r}.log"

        if [ -s "$log" ]
        then
            echo "Deja termine : ${n}x${n} - repetition $r"
            continue
        fi

        echo "Maillage ${n}x${n} - 12 workers - $b blocs - repetition $r/5"

        STARPU_NCPU=12 STARPU_NCUDA=0 STARPU_NOPENCL=0 \
        likwid-perfctr -c 0,1 -g ENERGY \
            ../../stencil_starpu_b${b} \
            --mesh-width "$n" \
            --mesh-height "$n" \
            --initial-mesh random \
            --nb-iterations 100 \
            --nb-repeat 1 \
            > "${log}.partial" 2>&1

        mv "${log}.partial" "$log"

    done
done

echo "Fin du benchmark StarPU"

