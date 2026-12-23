#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export DORY_MODEL=.local/v02/mixed/select.gguf THREADS=4 DORY_CACHE=per_loop DORY_GRAPH=glu
export GGML_HEXAGON_MBUF=128M,256M DORY_UBATCH=64 HTP_BUILD=rect-hmx-dma
export GGML_HEXAGON_PROFILE=0 GGML_HEXAGON_OPBATCH=2048
run() {
    export DORY_RESULTS=.local/v05/$1 GGML_HEXAGON_GDN_SELECT=$2 GGML_HEXAGON_OPQUEUE=$3
    mkdir -p "$DORY_RESULTS"
    local k=$4
    shift 4
    DORY_LOG=$DORY_RESULTS/k$k.log python scripts/cool-run.py timeout -k 2 35 taskset -c 0-3 python scripts/x2.py htp --loops "$k" "$@"
}
if [[ ${1:-} == --compiler ]]; then
    export DORY_GRAPH=learned
    for flag in o3 lto; do
        HOST_FLAGS=$flag python scripts/cool-run.py timeout -k 2 40 taskset -c 0-3 bash scripts/build-dma.sh rect-meter
        HTP_BUILD=rect-meter-$flag run compiler-$flag 5 8 4 --quick
    done
    exit
fi
if [[ ${1:-} == --meter ]]; then
    export HTP_BUILD=rect-meter-dma
    for depth in 8 1 4 2; do run meter-$depth 5 "$depth" 4 --quick; done
    exit
fi
if [[ ${1:-} == --tune ]]; then
    export DORY_GRAPH=learned
    GGML_HEXAGON_PROFILE=1 run profile 5 8 4 --quick
    GGML_HEXAGON_NHVX=6 run threads6 5 8 4 --quick
    GGML_HEXAGON_RT_REPACK=0 run flat 5 8 4 --quick
    GGML_HEXAGON_OPPOLL=0 run block 5 8 4 --quick
    GGML_HEXAGON_OPFUSION=98302 run fewer 5 8 4 --quick
    exit
fi
if [[ ${1:-} == --views ]]; then
    export DORY_GRAPH=views
    for k in 4 3 2 1; do run views 5 8 "$k" --quick; done
    run views-questions 5 8 4 --count 4
    GGML_HEXAGON_PROFILE=1 run views-profile 5 8 4 --quick
    exit
fi
if [[ ${1:-} == --learned ]]; then
    export DORY_GRAPH=learned
    for k in 4 1 2 3; do run learned 5 8 "$k" --quick; done
    run learned-questions 5 8 4 --count 4
    export HTP_BUILD=rect-meter-dma
    run learned-meter 5 8 4 --quick
    exit
fi
if [[ ${1:-} == --screen ]]; then
    run screen-hvx 2 8 4 --count 12
    export DORY_GRAPH=views
    run screen-views-hvx 2 8 4 --count 12
    run screen-views-auto 5 8 4 --count 12
    exit
fi
if [[ ${1:-} == --questions ]]; then
    for mode in 2 5; do run questions-$mode "$mode" 8 4 --count 4; done
    exit
fi
if (($# == 0)); then set -- 4 1 2 3; fi
for k; do
    [[ $k =~ ^[1-4]$ ]] || exit 2
    modes=(2 5 4)
    if (( k%2 == 0 )); then modes=(4 5 2); fi
    for mode in "${modes[@]}"; do run mode-$mode "$mode" 8 "$k" --quick; done
done
