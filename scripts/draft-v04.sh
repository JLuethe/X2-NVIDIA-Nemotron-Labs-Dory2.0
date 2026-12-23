#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DORY_RESULTS=.local/v04/draft THREADS=4 DORY_CACHE=per_loop
mkdir -p "$DORY_RESULTS"
export DORY_MODEL=.local/dory-x2-loop-q8.gguf
python scripts/cool-run.py timeout 20 taskset -c 0-2 .local/bench-env/bin/python scripts/draft.py --verifier
for k in 2 4; do
    if [[ $k == 2 ]]; then
        export DORY_MODEL=.local/v04/verify2.gguf
    else
        export DORY_MODEL=.local/dory-x2-loop-q8.gguf
    fi
    for mode in control draft; do
        opts=()
        if [[ $mode == draft ]]; then opts+=(--draft); fi
        DORY_LOG=$DORY_RESULTS/$k-$mode.log python scripts/cool-run.py timeout -k 2 28 taskset -c 0-3 \
            python scripts/x2.py cpu --loops "$k" --quick "${opts[@]}"
    done
done
