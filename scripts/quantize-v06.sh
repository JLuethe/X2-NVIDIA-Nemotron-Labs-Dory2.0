#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=.local/v06
if (($#==0)); then set -- recurrent quality; fi
echo '9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17  .local/dory-bf16.gguf' | sha256sum -c -
for variant; do
    opts=(--imatrix "$root/combined-select.gguf" --output-tensor-type q8_0
          --tensor-type '(loop_|state_update|ssm_alpha|ssm_beta).*[.]weight$=q8_0'
          --tensor-type 'blk[.]39[.]attn_k[.]weight$=q8_0')
    case $variant in
        recurrent) opts+=(--tensor-type 'blk[.](1[4-9]|2[0-9]|3[0-7])[.](ssm_out|attn_(q|k|v|gate|output))[.]weight$=q6_k') ;;
        quality) opts+=(--tensor-type '(ssm_out|attn_(q|k|v|gate|output))[.]weight$=q6_k'
                        --tensor-type 'ffn_down[.]weight$=q5_0' --token-embedding-type q5_0) ;;
        *) exit 2 ;;
    esac
    python scripts/cool-run.py timeout -k 2 48 taskset -c 0-5 .local/build/bin/llama-quantize \
        "${opts[@]}" .local/dory-bf16.gguf "$root/$variant.tmp.gguf" Q4_0 6 > "$root/$variant.log" 2>&1
    mv "$root/$variant.tmp.gguf" "$root/$variant.gguf"
    sha256sum "$root/$variant.gguf"
done
