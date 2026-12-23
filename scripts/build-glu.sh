#!/usr/bin/env bash
# Use the last-output cache for an isolated GLU fusion build.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py bash scripts/build-glu.sh; fi
src=$PWD/.local/glu-src
out=$PWD/.local/rect-glu
if [[ ! -f .local/rect-last/toolchain.cmake || ! -f .local/rect-last-dma/libggml-hexagon.so ]]; then
    bash scripts/build-last.sh
fi
mkdir -p "$out"
if [[ ! -d $src ]]; then
    mkdir "$src"
    cp -a .local/last-src/ggml "$src/"
    (cd "$src" && git apply --no-index "$OLDPWD/kernels/glu.patch")
fi
(cd "$src" && git apply --reverse --no-index --check "$OLDPWD/kernels/glu.patch")
cp -a .local/rect-last/{toolchain.cmake,dsp} "$out/"
touch "$src/ggml/src/ggml-hexagon/htp/glu-ops.c"
podman run --rm --network none --platform linux/amd64 -v "$src/ggml:/src/ggml:ro" -v "$out:/out" ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 bash -ec 'taskset -pc 0-1 "$$"; ninja -C /out/dsp -j1'
cp "$out"/dsp/libggml-htp-{,rect-}v81.so
[[ -d $out/incs ]] || cp -a .local/rect-eight/incs "$out/"
bash scripts/build-dma.sh rect-glu
