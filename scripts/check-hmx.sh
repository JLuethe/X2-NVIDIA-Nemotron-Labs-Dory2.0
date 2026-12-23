#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
dir=$PWD/.local/${HTP_BUILD:-rect-last-dma}
default_rpc=$PWD/../X2-Nemotron-3.5-Decision/.local/fastrpc-x2/src/.libs
if [[ -L .local/v04/rpc-lib ]]; then default_rpc=$PWD/.local/v04/rpc-lib; fi
rpc=${FASTRPC_LIB:-$default_rpc}
export LD_LIBRARY_PATH="$PWD/.local/rect/base/bin:$PWD/.local/build/bin:$dir/dsp:$rpc"
export ADSP_LIBRARY_PATH=$dir/dsp
export GGML_BACKEND_PATH="$dir/libggml-hexagon.so"
export GGML_NO_BACKTRACE=1 GGML_HEXAGON_PROFILE=1
if [[ ${HMX_REUSE:-0} != 1 ]]; then
    c++ -O2 -std=c++17 kernels/hmx-probe.cpp -I.local/llama.cpp/ggml/include -L"$PWD/.local/rect/base/bin" -L.local/build/bin -lggml -lggml-base -o "$dir/hmx-probe"
fi
log=$(mktemp)
trap 'rm "$log"' EXIT
"$dir/hmx-probe" 2>"$log" || { tail -30 "$log" >&2; exit 1; }
for rows in 32 64; do
    [[ $(grep -c "profile-op MUL_MAT|.*|64:$rows x 64:$rows -> $rows:$rows|.*|hmx-flat " "$log") == 4 ]] || {
        echo "Missing HMX dispatch for $rows rows" >&2
        exit 1
    }
done
echo "Verified eight HMX operations"
