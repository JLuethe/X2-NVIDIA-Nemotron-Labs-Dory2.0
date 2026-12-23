#!/usr/bin/env bash
# A short development probe. The reference file includes the exact input token IDs.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
out=.local/study
mkdir -p "$out"
ppl=.local/build/bin/llama-perplexity
base="$out/bf16-k1.logits"
opts=(-c 32 -b 32 -ub 32 -t 3 -tb 3 --chunks 1 --override-kv 'dory2.num_loops=int:1,dory2.recurrent_kv_cache_mode=str:per_loop')
if [[ ! -s "$base" ]]; then
    "$ppl" "${opts[@]}" -m .local/dory-bf16.gguf -f evaluation/kl.txt --save-all-logits "$base.tmp" >"$out/kl-ref.log" 2>&1
    mv "$base.tmp" "$base"
fi
for model in .local/dory-x2-loop-q8.gguf "$out"/{pure,km,q8,conventional,combined-v2}.gguf; do
    [[ -s "$model" ]] || continue
    name=$(basename "$model" .gguf)
    "$ppl" "${opts[@]}" -m "$model" --kl-divergence-base "$base" --kl-divergence >"$out/kl-$name.log" 2>&1
    grep -Eq '^[[:space:]]*1[[:space:]]+[0-9]+[.][0-9]+.*±.*%' "$out/kl-$name.log"
done
