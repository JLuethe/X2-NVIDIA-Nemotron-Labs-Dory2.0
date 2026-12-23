#!/usr/bin/env bash
# Compare tensor storage plans without writing model files.
set -euo pipefail
cd "$(dirname "$0")/.."
estimate_layout() {
    local label=$1 preset=$2
    shift 2
    .local/build/bin/llama-quantize --dry-run "$@" .local/dory-bf16.gguf \
        ".local/estimate-$label.gguf" "$preset" > ".local/$label.log" 2>&1
    printf '%s ' "$label"
    grep 'quant size' ".local/$label.log"
}
estimate_layout Q4_0 Q4_0
estimate_layout Q4_K_M Q4_K_M
estimate_layout protected Q4_0 --tensor-type '(loop_|state_update).*[.]weight$=q8_0'
