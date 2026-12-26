#!/bin/bash

set -euo pipefail

export LC_ALL=C

cd "$(dirname "$0")"

mkdir -p results

echo "size,workers,blocks,iterations,rep,time,gflops" \
    > results/scalabilite.csv

extract_results()
{
    awk -F, -v n="$1" -v p="$2" -v b="$3" '
        $1 ~ /^[0-9]+$/ && NF == 7 {
            if ($1 != n || $2 != n || $3 != 100 ||
                $4 != 5 || $6 <= 0 || $7 != 0) {
                invalid = 1
            } else {
                gflops = 18 * ($1-2) * ($2-2) * $3 / ($6 * 1e9)
                print $1 "," p "," b "," $3 "," $5 "," $6 "," gflops
                count++
            }
        }
        END {
            if (count != 5 || invalid)
                exit 1
        }
    ' "$4"
}

for n in 512 1024 2048
do
    case "$n" in
        512) b=24 ;;
        1024) b=24 ;;
        2048) b=48 ;;
    esac

    for p in 1 2 4 6 8 12 16 24
    do
        log="results/n${n}_p${p}_b${b}.log"

        if [ -f "$log" ] && \
            extract_results "$n" "$p" "$b" "$log" > results/current.tmp
        then
            echo "Deja termine : ${n}x${n} - $p workers - $b blocs"

            cat results/current.tmp >> results/scalabilite.csv

            continue
        fi

        echo "Maillage ${n}x${n} - $p workers - $b blocs"

        STARPU_NCPU=$p STARPU_NCUDA=0 STARPU_NOPENCL=0 \
        ../../stencil_starpu_b${b} \
            --mesh-width "$n" \
            --mesh-height "$n" \
            --initial-mesh random \
            --nb-iterations 100 \
            --nb-repeat 5 \
            > "${log}.partial" 2>&1

        if extract_results "$n" "$p" "$b" "${log}.partial" \
            > results/current.tmp
        then
            mv "${log}.partial" "$log"

            cat results/current.tmp >> results/scalabilite.csv
        else
            echo "Erreur dans les mesures : ${log}.partial"
            exit 1
        fi

    done
done

rm -f results/current.tmp

echo "Fin du benchmark de scalabilite"
