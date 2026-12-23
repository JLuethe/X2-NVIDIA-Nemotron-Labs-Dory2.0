#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/download.sh
out=.local/dory-x2-loop-q8.gguf
.local/build/bin/llama-quantize --tensor-type '(loop_|state_update).*[.]weight$=q8_0' \
    .local/dory-bf16.gguf "$out.tmp" Q4_0 "${THREADS:-4}"
mv "$out.tmp" "$out"
sha256sum "$out"
