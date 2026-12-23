#!/usr/bin/env bash
# Use the existing configured X2 tree including its DSP queue changes.
set -euo pipefail
cd "$(dirname "$0")/.."
src=${1:-../X2-Nemotron-3.5-Decision/.local/fastrpc-x2}
[[ -f $src/src/Makefile && -f $src/src/rpcmem_linux.c ]] || {
    echo "Pass the configured X2 FastRPC source directory" >&2
    exit 2
}
mkdir -p .local/v04
dir=$(mktemp -d "$PWD/.local/v04/rpc-prime.XXXXXXXX")
cp -a "$src/." "$dir/"
(cd "$dir" && git apply --no-index "$OLDPWD/kernels/rpc-prime.patch")
make -C "$dir/src" -j1 libcdsprpc.la
test -s "$dir/src/.libs/libcdsprpc.so.1"
printf 'export FASTRPC_LIB=%q\n' "$dir/src/.libs"
