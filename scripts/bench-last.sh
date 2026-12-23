#!/usr/bin/env bash
# Compare the marked graph and DSP as a pair with the unmarked prefill control.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
bash scripts/check-last.sh
export DORY_MODEL=.local/v02/mixed/select.gguf THREADS=4 GGML_HEXAGON_GDN_SELECT=2 DORY_CACHE=per_loop
export GGML_HEXAGON_MBUF=128M,256M DORY_UBATCH=64 DORY_RESULTS=.local/v04/hardware
mkdir -p "$DORY_RESULTS"
if (($# == 0)); then set -- 1 2 3 4; fi
for k; do
    [[ $k =~ ^[1234]$ ]] || exit 2
    builds=(rect-prefill rect-last-dma)
    if ((k % 2 == 0)); then builds=(rect-last-dma rect-prefill); fi
    for build in "${builds[@]}"; do
        graph=0
        if [[ $build == rect-last-dma ]]; then graph=1; fi
        DORY_GRAPH=$graph HTP_BUILD=$build DORY_LOG="$DORY_RESULTS/$build-$k.log" \
            python scripts/cool-run.py timeout -k 2 30 taskset -c 0-3 python scripts/x2.py htp --loops "$k" --quick
    done
done
