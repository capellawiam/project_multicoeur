#!/bin/bash

set -e

cd "$(dirname "$0")"

export STARPU_NCPU=12
export STARPU_NCUDA=0
export STARPU_NOPENCL=0

BIN="$(realpath ../stencil_maqao)"

for n in 512 1024 4096
do
    for v in 1 2 3
    do
        case "$v" in
            1) name="sequentielle" ;;
            2) name="avx2" ;;
            3) name="starpu" ;;
        esac

        xp="results/${name}_${n}"

        echo "========================================"
        echo "MAQAO : $name - ${n}x${n}"
        echo "========================================"

        if [ "$v" -eq 3 ]
        then
            maqao oneview -R1 -xp="$xp" -- \
                "$BIN" \
                --version "$v" \
                --mesh-width "$n" \
                --mesh-height "$n" \
                --initial-mesh random \
                --nb-iterations 1000 \
                --nb-repeat 1
        else
            taskset -c 0 maqao oneview -R1 -xp="$xp" -- \
                "$BIN" \
                --version "$v" \
                --mesh-width "$n" \
                --mesh-height "$n" \
                --initial-mesh random \
                --nb-iterations 1000 \
                --nb-repeat 1
        fi
    done
done
