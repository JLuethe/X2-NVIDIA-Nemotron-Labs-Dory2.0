#!/usr/bin/env bash
# Build a separate Linux host plugin with the same DSP and ggml-base ABI.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD/.local
variant=${1:-rect}
if [[ $variant == rect-guard ]]; then variant=rect-hmx; fi
[[ $variant == rect || $variant == rect-eight || $variant == rect-last || $variant == rect-glu || $variant == rect-hmx || $variant == rect-square || $variant == rect-vtcm || $variant == rect-pack4 || $variant == rect-pipeline || $variant == rect-meter ]] || exit 2
src_tree=$base/${variant#rect-}-src
out=$base/$variant-dma
flags=(-O1)
if [[ ${1:-} == rect-guard ]]; then out=$base/rect-guard-dma; fi
if [[ $variant == rect-meter ]]; then
    case ${HOST_FLAGS:-base} in
        base) ;;
        o3) flags=(-O3); out=$base/rect-meter-o3 ;;
        lto) flags=(-O3 -flto=1); out=$base/rect-meter-lto ;;
        *) exit 2 ;;
    esac
fi
[[ -f "$base/$variant/dsp/libggml-htp-rect-v81.so" ]] || {
    echo "Build $variant first" >&2
    exit 1
}
mkdir -p "$out"
tmp=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -r "$tmp"' EXIT
cp -a "$src_tree/ggml" "$tmp/"
if [[ ${1:-} == rect-guard ]]; then (cd "$tmp" && git apply --no-index "$OLDPWD/kernels/quarantine.patch"); fi
(cd "$tmp" && git apply --no-index "$OLDPWD/kernels/msm-prime.patch")
[[ -d $out/incs ]] || cp -a "$base/$variant"/incs "$out/"
cp -a "$base/$variant"/dsp "$out/"
src=$tmp/ggml
htp=$src/src/ggml-hexagon
cd "$out"
cc -O2 -fPIC -Idsp -Iincs -Iincs/stddef -I"$htp/htp" -c dsp/htp_iface_stub.c
c++ -fno-operator-names "${flags[@]}" -DNDEBUG -std=c++17 -fPIC -shared -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
    -I"$src/include" -I"$src/src" -I"$htp/htp" -Idsp -Iincs -Iincs/stddef \
    "$htp"/*.cpp htp_iface_stub.o -L"$base/build/bin" -lggml-base -ldl -pthread \
    -o libggml-hexagon.so
