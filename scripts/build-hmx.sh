#!/usr/bin/env bash
# Use the GLU cache for a rectangular HMX build.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py bash scripts/build-hmx.sh; fi
src=$PWD/.local/hmx-src
out=$PWD/.local/rect-hmx
if [[ ! -f .local/rect-glu/toolchain.cmake || ! -f .local/rect-glu-dma/libggml-hexagon.so ]]; then
    bash scripts/build-glu.sh
fi
mkdir -p "$out"
if [[ ! -d $src ]]; then
    mkdir "$src"
    cp -a .local/glu-src/ggml "$src/"
    (cd "$src" && git apply --no-index "$OLDPWD/kernels/hmx-rect.patch")
fi
(cd "$src" && git apply --reverse --no-index --check "$OLDPWD/kernels/hmx-rect.patch")
cp -a .local/rect-glu/{toolchain.cmake,dsp} "$out/"
touch "$src/ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c"
podman run --rm --network none --platform linux/amd64 -v "$src/ggml:/src/ggml:ro" -v "$out:/out" ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 bash -ec 'taskset -pc 0-1 "$$"; ninja -C /out/dsp -j1'
cp "$out"/dsp/libggml-htp-{,rect-}v81.so
[[ -d $out/incs ]] || cp -a .local/rect-eight/incs "$out/"
bash scripts/build-dma.sh rect-hmx
