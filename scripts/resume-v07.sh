#!/usr/bin/env bash
# Continue the interrupted X2 experiments on a prepared checkout after a reboot.
set -euo pipefail
source "$(dirname "$0")/v07-common.sh"
dir=.local/v07
mkdir -p "$dir"
if [[ ! -r /dev/fastrpc-cdsp || ! -w /dev/fastrpc-cdsp ]]; then
    echo 'Read/write access to /dev/fastrpc-cdsp is required.' >&2
    exit 1
fi
HTP_BUILD=rect-hmx-dma python scripts/cool-run.py timeout -k 2 35 taskset -c 0-3 python scripts/snapdragon.py \
    --after-boot "${1:?supply previous boot_epoch}" --reload rect --check-refs >"$dir/reload.jsonl"
scripts/test-decay.sh
GGML_HEXAGON_PROFILE=1 run decay-profile decay 4 --quick
run decay decay 4 --quick
scripts/test-pipeline.sh
for k in 2 3; do DORY_GRAPH=fold run fold hmx "$k" --quick; done
for graph in fold dual static; do
    DORY_GRAPH=$graph python scripts/cool-run.py timeout -k 2 32 taskset -c 0-3 python scripts/ttft-v07.py
done
scripts/bench-pipeline.sh
python scripts/report-v07.py
