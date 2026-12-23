#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py bash scripts/build-meter.sh; fi
src=$PWD/.local/meter-src
out=$PWD/.local/rect-meter
mkdir -p "$out"
if [[ ! -d $src ]]; then
    mkdir "$src"
    cp -a .local/hmx-src/ggml "$src/"
    (cd "$src" && git apply --no-index "$OLDPWD/kernels/host-meter.patch")
fi
(cd "$src" && git apply --reverse --check --no-index "$OLDPWD/kernels/host-meter.patch")
cp -a .local/rect-hmx/dsp "$out/"
[[ -d $out/incs ]] || cp -a .local/rect-hmx/incs "$out/"
bash scripts/build-dma.sh rect-meter
