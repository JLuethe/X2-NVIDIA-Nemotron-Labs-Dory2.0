#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=.local/v06
mkdir -p "$root"
export OPENBLAS_NUM_THREADS=1 DORY_IMATRIX_DIR=$root DORY_IMATRIX_POLICY=select
for k in 1 2 3 4; do
    python scripts/cool-run.py timeout -k 2 36 taskset -c 0-5 .local/study/llama-imatrix \
        -m .local/v03/head.gguf -f calibration/v6.txt -t 6 -tb 6 -c 128 -b 128 -ub 128 \
        --in-file ".local/v04/im-$k.gguf" --chunks 2 --no-ppl --process-output \
        --override-kv "dory2.num_loops=int:$k,dory2.recurrent_kv_cache_mode=str:per_loop" \
        -o "$root/im-$k.tmp.gguf" > "$root/im-$k.log" 2>&1
    mv "$root/im-$k.tmp.gguf" "$root/im-$k.gguf"
done
python scripts/cool-run.py timeout 25 taskset -c 0-3 .local/bench-env/bin/python scripts/combine-imatrix.py
