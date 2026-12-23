#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export HTP_BUILD=rect-pipeline-dma GGML_HEXAGON_PROFILE=1 GGML_HEXAGON_OPBATCH=32 GGML_HEXAGON_OPQUEUE=2
out=.local/v07/pipeline
mkdir -p "$out"
export CHECK_REUSE=0
for mode in 3 4 5; do
    GGML_HEXAGON_GDN_SELECT=$mode python scripts/cool-run.py timeout -k 2 30 taskset -c 0-3 \
        scripts/check-rect.sh --hmx >"$out/op-$mode.csv" 2>"$out/op-$mode.log"
    [[ $mode == 3 ]] || cmp "$out/op-$mode.csv" ".local/v05/op-$mode.csv"
    export CHECK_REUSE=1
done
