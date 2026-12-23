#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
out=.local/study
mkdir -p "$out"
for k in 1 2 3 4; do
    [[ ! -s "$out/im-$k.gguf" ]] || continue
    .local/study/llama-imatrix -m .local/dory-bf16.gguf -f calibration/corpus.txt \
        -t 3 -tb 3 -c 128 -b 128 -ub 128 --chunks 4 --no-ppl --process-output \
        --override-kv "dory2.num_loops=int:$k,dory2.recurrent_kv_cache_mode=str:per_loop" \
        -o "$out/im-$k.tmp.gguf" >"$out/im-$k.log" 2>&1
    mv "$out/im-$k.tmp.gguf" "$out/im-$k.gguf"
done
