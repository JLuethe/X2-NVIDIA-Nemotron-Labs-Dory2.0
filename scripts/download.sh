#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local
file=.local/dory-bf16.gguf
digest=9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17
if [[ ! -f $file ]]; then
 curl -fLsS --retry 5 -C - -o "$file.part" https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/a08b6fd522cfca5b2a5d63cb075073da944125c9/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
 echo "$digest  $file.part" | sha256sum -c -
 mv "$file.part" "$file"
fi
echo "$digest  $file" | sha256sum -c -
