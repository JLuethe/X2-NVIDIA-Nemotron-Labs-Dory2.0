#!/usr/bin/env bash
# Build the experimental layout in its own tree after scripts/build-rect.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
src=$PWD/.local/compact-src
rev=c7a2009584dce855eb7dece379010e89f1ceb521
if [[ ! -e "$src" ]]; then
    git clone --no-hardlinks .local/llama.cpp "$src"
    git -C "$src" checkout --detach "$rev"
    git -C "$src" apply "$PWD/kernels/hexagon-64x32.patch"
    git -C "$src" apply "$PWD/kernels/compact.patch"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
git -C "$src" apply --reverse --check "$PWD/kernels/compact.patch"
GGML_SRC="$src/ggml" HTP_BUILD=rect-compact LTO=0 bash scripts/hexagon-build.sh
cp .local/rect-compact/dsp/libggml-htp-{,rect-}v81.so
