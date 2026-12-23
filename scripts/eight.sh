#!/usr/bin/env bash
# Experimental four/eight-row comparison using a single DSP binary.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then
    exec python scripts/cool-run.py bash scripts/eight.sh "$@"
fi
ulimit -c 0
export HTP_BUILD=rect-eight
unset CHECK_REUSE
src=$PWD/.local/eight-src
rev=c7a2009584dce855eb7dece379010e89f1ceb521
out=.local/study/eight
quick=0
if [[ ${1:-} == --quick ]]; then quick=1; out+=-quick; shift; fi
mkdir -p "$out"
if [[ ${1:-} != --no-build ]]; then
    if [[ ! -e "$src" ]]; then
        git clone --no-hardlinks .local/llama.cpp "$src"
        git -C "$src" checkout --detach "$rev"
        for patch in hexagon-64x32 compact eight snapshots; do
            git -C "$src" apply "$PWD/kernels/$patch.patch"
        done
    fi
    [[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
    git -C "$src" apply --reverse --check "$PWD/kernels/snapshots.patch"
    GGML_SRC="$src/ggml" LTO=0 BUILD_JOBS=1 DSP_CPUS=0-1 bash scripts/hexagon-build.sh
    cp .local/rect-eight/dsp/libggml-htp-{,rect-}v81.so
fi
if [[ ${BUILD_ONLY:-0} == 1 ]]; then exit 0; fi
if [[ ${EIGHT_DMA:-0} == 1 ]]; then
    export HTP_BUILD=rect-eight-dma
fi
for mode in 1 2; do
    export GGML_HEXAGON_GDN_SELECT=$mode
    scripts/check-rect.sh --snapshots >"$out/snapshots-$mode.csv" 2>"$out/snapshots-$mode.log"
    export CHECK_REUSE=1
    scripts/check-rect.sh --compact >"$out/seq-$mode.csv" 2>"$out/seq-$mode.log"
    (( quick )) || scripts/check-rect.sh --stress >"$out/stress-$mode.csv" 2>"$out/stress-$mode.log"
    GGML_HEXAGON_PROFILE=$((quick ? 1 : 3)) scripts/check-rect.sh --extended >"$out/extra-$mode.csv" 2>"$out/trace-$mode.log"
    (( quick )) || python scripts/trace-rect.py <"$out/trace-$mode.log" >"$out/workers-$mode.csv"
done
for run in {1..6}; do
    for slot in 0 1; do
        mode=$((1+(run+slot)%2))
        GGML_HEXAGON_GDN_SELECT=$mode GGML_HEXAGON_PROFILE=1 scripts/check-rect.sh --extended \
            >"$out/check-$mode-$run.csv" 2>"$out/check-$mode-$run.log"
        grep 'profile-op GATED_DELTA_NET' "$out/check-$mode-$run.log" >"$out/time-$mode-$run.txt"
    done
done
python scripts/report-eight.py "$out" >"$out/summary.tmp"
mv "$out/summary.tmp" "$out/summary.json"
