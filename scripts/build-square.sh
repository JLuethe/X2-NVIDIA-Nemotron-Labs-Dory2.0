#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py timeout -k 3 105 bash scripts/build-square.sh; fi
src=$PWD/.local/square-src
out=$PWD/.local/rect-square
mkdir -p "$src" "$out"
[[ -d $src/ggml ]] || cp -a .local/hmx-src/ggml "$src/"
cp -a .local/rect-hmx/{toolchain.cmake,dsp} "$out/"
rm -f "$out/dsp/libggml-htp-rect-v81.so"
file=ggml/src/ggml-hexagon/htp/matmul-hvx.c
cp ".local/hmx-src/$file" "$src/$file"
cp ".local/hmx-src/${file%/htp/*}/htp-fusion.cpp" "$src/${file%/htp/*}/"
cp ".local/hmx-src/${file%/htp/*}/htp-lower.cpp" "$src/${file%/htp/*}/"
(cd "$src" && git apply --no-index "$OLDPWD/kernels/square.patch")
touch "$src/$file"
podman run --rm --network none --platform linux/amd64 -v "$src/ggml:/src/ggml:ro" -v "$out:/out" ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 bash -ec 'taskset -pc 0-1 "$$"; ninja -C /out/dsp -j1'
cp "$out"/dsp/libggml-htp-{,rect-}v81.so
[[ -d $out/incs ]] || cp -a .local/rect-hmx/incs "$out/"
bash scripts/build-dma.sh rect-square
