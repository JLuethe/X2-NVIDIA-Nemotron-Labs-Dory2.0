#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD/.local
out=$base/${HTP_BUILD:-hexagon}
mkdir -p "$out"
src=${GGML_SRC:-$base/llama.cpp/ggml}
image=ghcr.io/snapdragon-toolchain/arm64-linux:v0.8
limits=()
if [[ -n ${DSP_CPUS:-} ]]; then
    limits+=(--cpuset-cpus "$DSP_CPUS")
fi
podman run --rm "${limits[@]}" -e BUILD_JOBS="${BUILD_JOBS:-6}" -e LTO="${LTO:-1}" --network none --platform linux/amd64 \
    -v "$src:/src/ggml:ro" -v "$out:/out" "$image" bash -ec '
    src=/src/ggml/src/ggml-hexagon/htp
    cp -r "$HEXAGON_SDK_ROOT/incs" /out/
    cp "$src/cmake-toolchain.cmake" /out/toolchain.cmake
    if [ "$LTO" = 0 ]; then sed -i "s/ -flto / /" /out/toolchain.cmake; fi
    cmake -G Ninja -S "$src" -B /out/dsp -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=/out/toolchain.cmake \
      -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
      -DDSP_VERSION=v81 -DPREBUILT_LIB_DIR=toolv21_v81
    cmake --build /out/dsp -j"$BUILD_JOBS"'
htp=$src/src/ggml-hexagon
cd "$out"
cc -O2 -fPIC -Idsp -Iincs -Iincs/stddef -I"$htp/htp" -c dsp/htp_iface_stub.c
c++ -O2 -DNDEBUG -std=c++17 -fPIC -shared -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD \
    -I"$src/include" -I"$src/src" -I"$htp/htp" -Idsp -Iincs -Iincs/stddef \
    "$htp"/*.cpp htp_iface_stub.o -L"$base/build/bin" -lggml-base -ldl -pthread \
    -o libggml-hexagon.so
