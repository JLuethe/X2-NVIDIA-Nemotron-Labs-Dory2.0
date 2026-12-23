#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then
    exec python scripts/cool-run.py timeout -k 2 50 taskset -c 0-5 bash "$0" "$@"
fi
out=.local/v03
opts=(--imatrix "$out/combined.gguf" --tensor-type '(loop_|state_update).*[.]weight$=q8_0'
      --output-tensor-type q4_0 --tensor-type 'blk[.]18[.]ssm_out[.]weight$=q6_k'
      --tensor-type 'blk[.]30[.]ssm_out[.]weight$=q5_0'
      --tensor-type 'blk[.]39[.]attn_k[.]weight$=q8_0')
if [[ ${1:-} == --dry-run ]]; then
    exec .local/build/bin/llama-quantize --dry-run "${opts[@]}" .local/dory-bf16.gguf Q4_0
fi
echo '9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17  .local/dory-bf16.gguf' | sha256sum -c -
.local/build/bin/llama-quantize "${opts[@]}" .local/dory-bf16.gguf "$out/compact.tmp.gguf" Q4_0 6 >"$out/quantize.log" 2>&1
[[ $(stat -c %s "$out/compact.tmp.gguf") -lt 2500000000 ]]
mv "$out/compact.tmp.gguf" "$out/compact.gguf"
sha256sum "$out/compact.gguf"
