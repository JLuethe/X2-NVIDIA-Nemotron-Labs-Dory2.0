#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (($#==0)); then set -- head balanced quality ultra q8; fi
for k in 1 2 3 4; do
    for model; do
        modes=(per_loop)
        if [[ $model == head ]]; then modes+=(last_loop); fi
        for mode in "${modes[@]}"; do
            if [[ ${RESUME:-0} == 1 && -s .local/v04/screen/$model/$mode/$k.json ]]; then continue; fi
            python scripts/cool-run.py timeout -k 2 30 taskset -c 0-3 python scripts/screen-v04.py "$model" "$k" "$mode"
        done
    done
done
