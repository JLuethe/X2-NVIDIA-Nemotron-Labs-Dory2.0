#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ulimit -c 0
export DORY_MODEL=.local/v02/mixed/select.gguf THREADS=4 DORY_CACHE=per_loop DORY_GRAPH=views
export GGML_HEXAGON_MBUF=128M,256M DORY_UBATCH=64 GGML_HEXAGON_GDN_SELECT=5
export GGML_HEXAGON_PROFILE=0 GGML_HEXAGON_OPBATCH=2048 GGML_HEXAGON_OPQUEUE=8
run() {
    export DORY_RESULTS=.local/v06/$1 HTP_BUILD=rect-$2-dma
    mkdir -p "$DORY_RESULTS"
    local k=$3
    shift 3
    DORY_LOG=$DORY_RESULTS/k$k.log python scripts/cool-run.py timeout -k 2 35 taskset -c 0-3 python scripts/x2.py htp --loops "$k" "$@"
}
