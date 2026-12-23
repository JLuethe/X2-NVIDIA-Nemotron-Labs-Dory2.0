#!/usr/bin/env bash
# Bound each independently restartable batch. Commit each completed answer.
set -euo pipefail
cd "$(dirname "$0")/.."
if (($#==0)); then set -- bf16 mixed; fi
for model; do
    for k in 1 4 2 3; do
        path=.local/v07/answers/$model/$k
        for attempt in 1 2 3 4 5 6 7 8; do
            start=$(find "$path" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l || true)
            if ((start == 8)); then break; fi
            count=2
            if [[ $model == bf16 ]]; then count=$(( 9 / (k+1) )); fi
            rc=0
            python scripts/cool-run.py timeout -k 2 35 taskset -c 0-7 python scripts/compare-v07.py "$model" "$k" --start "$start" --count "$count" || rc=$?
            [[ $rc == 0 || $rc == 124 ]] || exit "$rc"
            [[ $(find "$path" -maxdepth 1 -name '*.json' | wc -l) -gt $start ]] || exit 1
        done
        [[ $(find "$path" -maxdepth 1 -name '*.json' | wc -l) == 8 ]] || exit 1
    done
done
