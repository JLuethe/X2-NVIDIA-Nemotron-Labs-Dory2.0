#!/usr/bin/env bash
# Build a separate Linux host plugin with the same DSP and ggml-base ABI.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD/.local
variant=${1:-rect}
[[ $variant == rect || $variant == rect-eight || $variant == rect-last || $variant == rect-glu ]] || exit 2
src_tree=$base/${variant#rect-}-src
out=$base/$variant-dma
[[ -f "$base/$variant/dsp/libggml-htp-rect-v81.so" ]] || {
    echo "Build $variant first" >&2
    exit 1
}
mkdir -p "$out"
tmp=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -r "$tmp"' EXIT
cp -a "$src_tree/ggml" "$tmp/"
(cd "$tmp" && git apply --no-index "$OLDPWD/kernels/msm-prime.patch")
[[ -d $out/incs ]] || cp -a "$base/$variant"/incs "$out/"
cp -a "$base/$variant"/dsp "$out/"
src=$tmp/ggml
htp=$src/src/ggml-hexagon
cd "$out"
cc -O2 -fPIC -Idsp -Iincs -Iincs/stddef -I"$htp/htp" -c dsp/htp_iface_stub.c
c++ -fno-operator-names -O1 -DNDEBUG -std=c++17 -fPIC -shared -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
    -I"$src/include" -I"$src/src" -I"$htp/htp" -Idsp -Iincs -Iincs/stddef \
    "$htp"/*.cpp htp_iface_stub.o -L"$base/build/bin" -lggml-base -ldl -pthread \
    -o libggml-hexagon.so
