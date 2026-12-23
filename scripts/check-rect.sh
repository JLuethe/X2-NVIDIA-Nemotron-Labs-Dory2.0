#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
dir=$PWD/.local/${HTP_BUILD:-rect}
default_rpc=$PWD/../X2-Nemotron-3.5-Decision/.local/fastrpc-x2/src/.libs
if [[ -L .local/v04/rpc-lib ]]; then default_rpc=$PWD/.local/v04/rpc-lib; fi
rpc=${FASTRPC_LIB:-$default_rpc}
export LD_LIBRARY_PATH="$PWD/.local/rect/base/bin:$PWD/.local/build/bin:$dir/dsp:$rpc"
export ADSP_LIBRARY_PATH=$dir/dsp
export GGML_BACKEND_PATH="$dir/libggml-hexagon.so"
export GGML_NO_BACKTRACE=1
if [[ ${CHECK_REUSE:-0} != 1 ]]; then
    c++ -O2 -std=c++17 kernels/check.cpp -I.local/llama.cpp/ggml/include -L"$PWD/.local/rect/base/bin" -L.local/build/bin -lggml -lggml-base -o "$dir/check"
fi
"$dir/check" "$@"
