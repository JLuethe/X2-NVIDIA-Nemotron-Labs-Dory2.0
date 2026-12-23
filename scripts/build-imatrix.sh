#!/usr/bin/env bash
# Build a private collector with a guard for graph nodes that lack matrix inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
src=$PWD/.local/llama.cpp
lib=$PWD/.local/build/bin
mkdir -p .local/study
sed '/std::string wname = filter_tensor_name(src0->name);/i\    if (!src0 || !src1) return false;' "$src/tools/imatrix/imatrix.cpp" >.local/study/imatrix.cpp
grep -q 'if (!src0 || !src1)' .local/study/imatrix.cpp
c++ -O3 -DNDEBUG -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DLLAMA_SHARED -DLLAMA_SUBPROCESS \
    -I"$src/common" -I"$src/vendor" -I"$src/include" -I"$src/ggml/include" -I"$src/tools/imatrix" \
    .local/study/imatrix.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama-common -lllama -lggml -lggml-cpu -lggml-base \
    .local/build/common/libllama-common-base.a -o .local/study/llama-imatrix
