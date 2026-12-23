#!/usr/bin/env bash
# Compare the marked graph and DSP as a pair with the unmarked prefill control.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
bash scripts/check-last.sh
export DORY_MODEL=.local/v02/mixed/select.gguf THREADS=4 GGML_HEXAGON_GDN_SELECT=2 DORY_CACHE=per_loop
export GGML_HEXAGON_MBUF=128M,256M DORY_UBATCH=64 DORY_RESULTS=.local/v04/hardware
mkdir -p "$DORY_RESULTS"
for build in rect-prefill rect-last-dma; do
    graph=0
    if [[ $build == rect-last-dma ]]; then graph=1; fi
    DORY_GRAPH=$graph HTP_BUILD=$build DORY_LOG="$DORY_RESULTS/$build.log" \
        python scripts/cool-run.py timeout -k 2 30 taskset -c 0-3 python scripts/x2.py htp --loops 1 --quick
done
