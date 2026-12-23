#!/usr/bin/env bash
# Hold the input text and output layout fixed across both importance matrices.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
out=.local/study
echo '9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17  .local/dory-bf16.gguf' | sha256sum -c -
for name in conventional combined-v2; do
    mat=conventional-im
    if [[ $name == combined-v2 ]]; then mat=combined; fi
    [[ -s "$out/$name.gguf" ]] && continue
    [[ $(df -PB1 "$out" | awk 'NR==2 {print $4}') -gt 12000000000 ]] || exit 1
    .local/build/bin/llama-quantize --imatrix "$out/$mat.gguf" \
        --tensor-type '(loop_|state_update).*[.]weight$=q8_0' \
        .local/dory-bf16.gguf "$out/$name.tmp.gguf" Q4_0 3 >"$out/$name.build.log" 2>&1
    mv "$out/$name.tmp.gguf" "$out/$name.gguf"
    sha256sum "$out/$name.gguf" >"$out/$name.sha256"
done
