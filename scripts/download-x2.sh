#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local
file=.local/dory-x2-loop-q8.gguf
digest=6a363bbfed3204c91c2ee9258d063034f2e94bf639e7e430ee957ff59a6518a1
if [[ ! -f $file ]]; then
    curl -fLsS --retry 4 -C - -o "$file.part" https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/Dory2.0-4B-X2-Loop-Q8-v0.1.gguf
    echo "$digest  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
fi
echo "$digest  $file" | sha256sum -c -
