#!/usr/bin/env bash
# Build the opt-in HVX variant without altering the reference tree or server.
set -euo pipefail
cd "$(dirname "$0")/.."
rev=c7a2009584dce855eb7dece379010e89f1ceb521
src=$PWD/.local/rect-src
out=$PWD/.local/rect
patch=$PWD/kernels/hexagon-64x32.patch
[[ -x .local/build/bin/llama-server && $(git -C .local/llama.cpp rev-parse HEAD) == "$rev" ]] ||
    { echo "Run scripts/build.sh first" >&2; exit 1; }
if [[ ! -d "$src/.git" ]]; then
    git clone --no-hardlinks --no-checkout .local/llama.cpp "$src"
    git -C "$src" checkout --detach "$rev"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
if git -C "$src" diff --quiet HEAD; then
    git -C "$src" apply "$patch"
fi
git -C "$src" diff --default-prefix --full-index HEAD | cmp - "$patch" || {
    echo "Unexpected source changes. Keep local work and move .local/rect-src aside before rebuilding." >&2
    exit 1
}
cmake -S "$src" -B "$out/base" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$out/base" --target ggml-base -j"${JOBS:-6}"
GGML_SRC="$src/ggml" HTP_BUILD=rect LTO=0 bash scripts/hexagon-build.sh
cp "$out/dsp/libggml-htp-v81.so" "$out/dsp/libggml-htp-rect-v81.so"
