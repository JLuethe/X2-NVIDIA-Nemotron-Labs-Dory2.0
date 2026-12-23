#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export DORY_MODEL=.local/v02/mixed/select.gguf THREADS=4 GGML_HEXAGON_GDN_SELECT=2 DORY_CACHE=per_loop
export GGML_HEXAGON_MBUF=128M,256M DORY_UBATCH=64
for k in "${@:-1}"; do
    variants=(rect-overlap rect-decode)
    if ((k%2==0)); then variants=(rect-decode rect-overlap); fi
    for build in "${variants[@]}"; do
        export HTP_BUILD=$build DORY_RESULTS=.local/decode/bench
        mkdir -p "$DORY_RESULTS"
        DORY_LOG=$DORY_RESULTS/$build-$k.log GGML_HEXAGON_PROFILE=0 python scripts/cool-run.py timeout -k 2 20 taskset -c 0-3 python scripts/x2.py htp --loops "$k" --quick
    done
done
