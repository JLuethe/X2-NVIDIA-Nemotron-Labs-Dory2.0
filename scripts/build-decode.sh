#!/usr/bin/env bash
# Reuse the overlap build cache. The host plugin and RPC interface are unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py bash scripts/build-decode.sh; fi
src=$PWD/.local/decode-src
out=$PWD/.local/rect-decode
if [[ ! -f .local/rect-overlap/toolchain.cmake || ! -f .local/rect-overlap/libggml-hexagon.so ]]; then
    bash scripts/build-overlap.sh
fi
mkdir -p "$out"
if [[ ! -d $src ]]; then
    mkdir "$src"
    cp -a .local/overlap-src/ggml "$src/"
    (cd "$src" && git apply --no-index "$OLDPWD/kernels/decode.patch")
fi
(cd "$src" && git apply --reverse --no-index --check "$OLDPWD/kernels/decode.patch")
cp -a .local/rect-overlap/{toolchain.cmake,dsp} "$out/"
cp .local/rect-overlap/libggml-hexagon.so "$out/"
touch "$src/ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c"
podman run --rm --network none --platform linux/amd64 -v "$src/ggml:/src/ggml:ro" -v "$out:/out" ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 bash -ec 'taskset -pc 0-1 "$$"; ninja -C /out/dsp -j1'
cp "$out"/dsp/libggml-htp-{,rect-}v81.so
