#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py timeout -k 3 105 bash scripts/build-direct.sh; fi
src=$PWD/.local/direct-src
out=$PWD/.local/rect-direct-dma
mkdir -p "$src" "$out"
[[ -d $src/ggml ]] || cp -a .local/hmx-src/ggml "$src/"
cp -a .local/rect-hmx/{toolchain.cmake,dsp} "$out/"
rm -f "$out/dsp/libggml-htp-rect-v81.so"
cp .local/rect-hmx-dma/libggml-hexagon.so "$out/"
file=ggml/src/ggml-hexagon/htp/hvx-mm-kernels-tiled.h
cp ".local/hmx-src/$file" "$src/$file"
cp ".local/hmx-src/${file%/*}/matmul-hvx.c" "$src/${file%/*}/"
(cd "$src" && git apply --no-index "$OLDPWD/kernels/direct.patch")
touch "$src/$file"
podman run --rm --network none --platform linux/amd64 -v "$src/ggml:/src/ggml:ro" -v "$out:/out" ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 bash -ec 'taskset -pc 0-1 "$$"; ninja -C /out/dsp -j1'
cp "$out"/dsp/libggml-htp-{,rect-}v81.so
