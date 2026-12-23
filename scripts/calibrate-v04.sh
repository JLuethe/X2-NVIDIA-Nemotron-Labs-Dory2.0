#!/usr/bin/env bash
# Collect four short independent budgets with the same expanded proxy input.
set -euo pipefail
cd "$(dirname "$0")/.."
root=.local/v04
mkdir -p "$root"
cat calibration/{v4,corpus,extension}.txt > "$root/corpus.txt"
collect() {
    local model=$1 k=$2 dest=$3 file=$4 offset=$5 count=$6 ctx=$7
    shift 7
    if [[ ${RESUME:-0} == 1 && -s $root/$dest.gguf && $(stat -c %s "$root/$dest.gguf") -gt 1000000 ]]; then
        return
    fi
    python scripts/cool-run.py timeout -k 2 36 taskset -c 0-5 .local/study/llama-imatrix \
        -m "$model" -f "$file" -t 6 -tb 6 -c "$ctx" -b "$ctx" -ub "$ctx" \
        --from-chunk "$offset" --chunks "$count" "$@" --no-ppl --process-output \
        --override-kv "dory2.num_loops=int:$k,dory2.recurrent_kv_cache_mode=str:per_loop" \
        -o "$root/$dest.tmp.gguf" > "$root/$dest.log" 2>&1
    [[ $(stat -c %s "$root/$dest.tmp.gguf") -gt 1000000 ]]
    mv "$root/$dest.tmp.gguf" "$root/$dest.gguf"
}
if [[ ${1:-} == bf16 ]]; then
    for k in 1 2 3 4; do
        for model in dory-bf16 v03/head; do
            collect ".local/$model.gguf" "$k" "probe-${model##*/}-$k" "$root/corpus.txt" 0 1 16
        done
    done
    exit
fi
if (($#==0)); then set -- 1 2 3 4; fi
for k; do
    [[ $k =~ ^[1234]$ ]] || exit 2
    prev=()
    offsets=(0 5 10 15)
    if ((k == 4)); then offsets=(0 5 8 11 14); fi
    for i in "${offsets[@]}"; do
        chunks=5
        if ((k == 4 && i >= 5)); then chunks=3; fi
        collect .local/v03/head.gguf "$k" "part-$k-$i" "$root/corpus.txt" "$i" "$chunks" 128 "${prev[@]}"
        prev=(--in-file "$root/part-$k-$i.gguf")
    done
    cp "${prev[1]}" "$root/im-$k.gguf"
done
export DORY_IMATRIX_DIR=$root
.local/bench-env/bin/python scripts/combine-imatrix.py --baseline > "$root/coverage.json"
.local/bench-env/bin/python scripts/combine-imatrix.py
for policy in deep maximum select; do
    DORY_IMATRIX_POLICY=$policy .local/bench-env/bin/python scripts/combine-imatrix.py
done
