#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export DORY_MODEL=.local/v02/mixed/select.gguf THREADS=4 GGML_HEXAGON_GDN_SELECT=2 DORY_CACHE=per_loop
export GGML_HEXAGON_MBUF=128M,256M DORY_UBATCH=64 HTP_BUILD=rect-last-dma DORY_GRAPH=features
root=.local/v04/overhead
run() {
    export DORY_RESULTS=$root/$1 GGML_HEXAGON_OPBATCH=$2 GGML_HEXAGON_PROFILE=$3 GGML_SCHED_DEBUG=$4
    mkdir -p "$DORY_RESULTS"
    DORY_LOG=$DORY_RESULTS/k$5.log python scripts/cool-run.py timeout -k 2 35 taskset -c 0-3 python scripts/x2.py htp --loops "$5" --quick
}
if [[ ${1:-} == --questions ]]; then
    export DORY_RESULTS=$root/questions
    mkdir -p "$DORY_RESULTS"
    for mode in 1 decode-features glu; do
        if [[ $mode == glu ]]; then export HTP_BUILD=rect-glu-dma; fi
        DORY_GRAPH=$mode DORY_LOG=$DORY_RESULTS/$mode.log python scripts/cool-run.py \
            timeout -k 2 30 taskset -c 0-3 python scripts/x2.py htp --loops 4 --count 4
    done
    exit
fi
if [[ ${1:-} == --glu ]]; then
    export DORY_GRAPH=glu HTP_BUILD=rect-glu-dma
    python scripts/cool-run.py timeout -k 2 15 taskset -c 0-3 scripts/check-glu.sh
    run fused-trace 2048 1 2 4
    for k in 1 2 3 4; do run fused 2048 0 0 "$k"; done
    exit
fi
if [[ ${1:-} == --trace ]]; then
    DORY_GRAPH=1 run control 2048 1 2 4
    run split 2048 1 2 4
    run single 4096 1 2 4
    exit
fi
if [[ ${1:-} == --decode-only ]]; then
    export DORY_GRAPH=decode-features
    for k in 4 3 2 1; do run decode 2048 0 0 "$k"; done
    exit
fi
for k in 4 1 2 3; do run fast 2048 0 0 "$k"; done
run wide 4096 0 0 4
GGML_HEXAGON_OPQUEUE=1 run serial 2048 0 0 4
