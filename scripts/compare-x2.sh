#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export HTP_BUILD=rect-eight-dma DORY_CACHE=per_loop THREADS=4
if [[ ${1:-} == micro ]]; then
    for mode in cpu htp hybrid; do
        args=(htp)
        if [[ $mode == cpu ]]; then args=(cpu); elif [[ $mode == hybrid ]]; then args+=(--low-memory); fi
        DORY_RESULTS=.local/v02/micro python scripts/cool-run.py timeout -k 2 18 taskset -c 0-3 python scripts/x2.py "${args[@]}" --loops 1 --micro
    done
    exit 0
fi
for k in "${@:-1}"; do
    modes=(4 8)
    if ((k%2==0)); then modes=(8 4); fi
    for mode in "${modes[@]}" cpu; do
        export DORY_RESULTS=.local/v02/$mode
        mkdir -p "$DORY_RESULTS"
        export DORY_LOG=$DORY_RESULTS/k$k.log
        args=(htp)
        export GGML_HEXAGON_GDN_SELECT=2
        case $mode in
            4) export GGML_HEXAGON_GDN_SELECT=1 ;;
            cpu) args=(cpu) ;;

        esac
        echo "k=$k mode=$mode"
        python scripts/cool-run.py timeout -k 2 20 taskset -c 0-3 python scripts/x2.py "${args[@]}" --loops "$k" --quick || { echo "Stopped $mode at $k" >&2; exit 1; }
    done
done
