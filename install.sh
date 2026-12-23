#!/usr/bin/env bash
# Linux ARM64, after FastRPC and CDSP access have been set up.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python3 scripts/cool-run.py bash install.sh "$@"; fi
[[ $(uname -m) == aarch64 && $(uname -s) == Linux ]] || { echo 'Requires ARM64 Linux' >&2; exit 1; }
device=htp
if [[ ${1:-} == --cpu ]]; then device=cpu; shift; fi
rpc=${FASTRPC_LIB:-../X2-Nemotron-3.5-Decision/.local/fastrpc-x2/src/.libs}
[[ $device == cpu ]] || [[ -r "$rpc/libcdsprpc.so" && -w /dev/fastrpc-cdsp && -w /dev/dri/renderD128 ]] || {
    echo 'Complete FastRPC and device setup in HEXAGON.md first' >&2; exit 1;
}
export JOBS=${JOBS:-2} BUILD_JOBS=1 DSP_CPUS=0-1 THREADS=4
export LD_LIBRARY_PATH="$PWD/.local/build/bin:${LD_LIBRARY_PATH:-/usr/lib}"
file=.local/v02/select.gguf
mkdir -p .local/v02
digest=12ca535ae8f3407ed0cc0687c0710bfd5c07d9c3756bc9fee6984b9330a510c5
name=Dory2.0-4B-X2-Select-v0.2.gguf
if [[ ${1:-} == --mixed && $# == 1 ]]; then
    file=.local/v02/mixed/select.gguf
    mkdir -p .local/v02/mixed
    digest=7f5f6ccdbeae3c09c3576bba0ef7c856b23b898fdd89747802bc6dee30367aa3
    name=Dory2.0-4B-X2-Select-Q5-Q6-v0.2.gguf
elif [[ ${1:-} == --compact && $# == 1 ]]; then
    file=.local/v03/compact.gguf
    mkdir -p .local/v03
    digest=92352a67bcfccf905624dc06a34e5d54726968afa8c1f6094c2fe076de0213e8
    name=Dory2.0-4B-X2-Compact-v0.3.gguf
elif [[ ${1:-} == --head && $# == 1 ]]; then
    file=.local/v03/head.gguf
    mkdir -p .local/v03
    digest=5136c6229e3b37e54c7e95faec5d68350c075ec5b2d5fca2adf7307594a79c3d
    name=Dory2.0-4B-X2-Q8-Head-v0.3.gguf
elif (( $# )); then
    echo 'Usage: ./install.sh [--cpu] [--mixed|--compact|--head]' >&2
    exit 2
fi
if [[ ! -f $file ]]; then
    curl -fLsS -C - --retry 3 -o "$file.part" https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/"$name"
    echo "$digest  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
else
    echo "$digest  $file" | sha256sum -c -
fi
[[ -x .local/build/bin/llama-server ]] || bash scripts/build.sh
if [[ $device == htp ]]; then
    [[ -f .local/rect/base/bin/libggml-base.so.1 ]] || bash scripts/build-rect.sh
    if [[ ! -f .local/rect-eight-dma/libggml-hexagon.so || ! -f .local/rect-eight-dma/dsp/libggml-htp-rect-v81.so ]]; then
        BUILD_ONLY=1 bash scripts/eight.sh
        bash scripts/build-dma.sh rect-eight
    fi
fi
DORY_MODEL=$file HTP_BUILD=rect-eight-dma python3 scripts/x2.py "$device" --loops 1 --count 1 | tee .local/v02/install.log
grep -q "addition .42. True " .local/v02/install.log
suffix=
if [[ $device == cpu ]]; then suffix=" --cpu"; fi
echo "Ready. Start ./dory${1:+ $1} 2$suffix or ./dory${1:+ $1} auto$suffix"
