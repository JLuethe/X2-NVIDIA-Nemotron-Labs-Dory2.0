#!/usr/bin/env bash
# BF16 is the source for every build. Keep the v0.3 matrix fixed to isolate precision.
set -euo pipefail
cd "$(dirname "$0")/.."
root=.local/v04
mkdir -p "$root"
echo 'd0ba28ea0ac1169792f24932304678e48b01609c8152e634363563f1ab19e2c5  .local/v03/combined.gguf' | sha256sum -c -
if (($# == 0)); then set -- balanced quality ultra; fi
for name; do
    opts=(--imatrix .local/v03/combined.gguf --output-tensor-type q8_0
          --tensor-type '(loop_|state_update|ssm_alpha|ssm_beta).*[.]weight$=q8_0'
          --tensor-type 'blk[.]39[.]attn_k[.]weight$=q8_0')
    case $name in
        balanced) fmt=q5_0 ;;
        quality) fmt=q6_k; opts+=(--tensor-type 'ffn_down[.]weight$=q5_0' --token-embedding-type q5_0) ;;
        ultra) fmt=q8_0; opts+=(--tensor-type 'ffn_down[.]weight$=q8_0' --token-embedding-type q8_0) ;;
        *) exit 2 ;;
    esac
    opts+=(--tensor-type "(ssm_out|attn_(q|k|v|gate|output))[.]weight$=$fmt")
    python scripts/cool-run.py timeout -k 2 48 taskset -c 0-5 .local/build/bin/llama-quantize \
        "${opts[@]}" .local/dory-bf16.gguf "$root/$name.tmp.gguf" Q4_0 6 > "$root/$name.log" 2>&1
    mv "$root/$name.tmp.gguf" "$root/$name.gguf"
    stat -c '%n %s' "$root/$name.gguf"
done
