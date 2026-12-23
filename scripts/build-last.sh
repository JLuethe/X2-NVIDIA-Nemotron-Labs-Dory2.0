#!/usr/bin/env bash
# Reuse the prefill build cache. Rebuild the host with the third-step flag.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py bash scripts/build-last.sh; fi
src=$PWD/.local/last-src
out=$PWD/.local/rect-last
if [[ ! -f .local/rect-prefill/toolchain.cmake || ! -f .local/rect-prefill/libggml-hexagon.so ]]; then
    bash scripts/build-prefill.sh
fi
mkdir -p "$out"
if [[ ! -d $src ]]; then
    mkdir "$src"
    cp -a .local/prefill-src/ggml "$src/"
    (cd "$src" && git apply --no-index "$OLDPWD/kernels/last-output.patch")
fi
(cd "$src" && git apply --reverse --no-index --check "$OLDPWD/kernels/last-output.patch")
cp -a .local/rect-prefill/{toolchain.cmake,dsp} "$out/"
touch "$src/ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c"
podman run --rm --network none --platform linux/amd64 -v "$src/ggml:/src/ggml:ro" -v "$out:/out" ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 bash -ec 'taskset -pc 0-1 "$$"; ninja -C /out/dsp -j1'
cp "$out"/dsp/libggml-htp-{,rect-}v81.so
cp -a .local/rect-eight/incs "$out/"
bash scripts/build-dma.sh rect-last
