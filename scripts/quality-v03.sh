#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export THREADS=4 DORY_CACHE=per_loop
if (($# == 0)); then set -- mixed compact head; fi
for variant; do
    case "$variant" in
        mixed) export DORY_MODEL=.local/v02/mixed/select.gguf ;;
        compact) export DORY_MODEL=.local/v03/compact.gguf ;;
        head) export DORY_MODEL=.local/v03/head.gguf ;;
        *) exit 2 ;;
    esac
    export DORY_RESULTS=.local/v03/quality/$variant
    mkdir -p "$DORY_RESULTS"
    for k in 1 2 3 4; do
        DORY_LOG="$DORY_RESULTS/$k.log" python scripts/cool-run.py timeout -k 2 48 taskset -c 0-3 \
            python scripts/x2.py cpu --loops "$k" --count 12 >"$DORY_RESULTS/$k.txt"
        grep -c ' True ' "$DORY_RESULTS/$k.txt" || true
    done
done
