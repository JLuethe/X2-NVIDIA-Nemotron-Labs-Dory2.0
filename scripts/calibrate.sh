#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py bash scripts/calibrate.sh "$@"; fi
out=.local/study
corpus=calibration/corpus.txt
chunks=4
if [[ ${1:-} == --expanded ]]; then
    hash=$(cat calibration/{corpus,extension}.txt | sha256sum | cut -c1-16)
    out=$out/expanded-$hash
    mkdir -p "$out"
    corpus=$out/corpus.txt
    cat calibration/{corpus,extension}.txt >"$corpus"
    chunks=-1
    echo "Expanded results in $out"
elif (( $# )); then
    exit 2
fi
mkdir -p "$out"
for k in 1 2 3 4; do
    [[ ! -s "$out/im-$k.gguf" ]] || continue
    .local/study/llama-imatrix -m .local/dory-bf16.gguf -f "$corpus" \
        -t 3 -tb 3 -c 128 -b 128 -ub 128 --chunks "$chunks" --no-ppl --process-output \
        --override-kv "dory2.num_loops=int:$k,dory2.recurrent_kv_cache_mode=str:per_loop" \
        -o "$out/im-$k.tmp.gguf" >"$out/im-$k.log" 2>&1
    mv "$out/im-$k.tmp.gguf" "$out/im-$k.gguf"
done
