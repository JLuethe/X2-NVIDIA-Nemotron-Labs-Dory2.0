#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=c7a2009584dce855eb7dece379010e89f1ceb521
src=.local/llama.cpp
if [[ ! -d "$src/.git" ]]; then
 git init -q "$src"
fi
if ! git -C "$src" cat-file -e "$rev^{commit}" 2>/dev/null; then
 git -C "$src" fetch --depth=1 https://github.com/shan18/llama.cpp.git "$rev"
fi
git -C "$src" checkout --detach "$rev"
cmake -S "$src" -B .local/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF -DGGML_HEXAGON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_APP=OFF
cmake --build .local/build --parallel "${JOBS:-12}" --target llama-server llama-quantize llama-imatrix llama-perplexity
cc -shared -fPIC -O2 -Wall -Wextra -I"$src/ggml/include" scripts/trace.c -ldl -o .local/trace.so
