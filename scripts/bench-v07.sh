#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/v07-common.sh"
case $1 in
    control) mode=hmx ;;
    pack4|direct) mode=$1 ;;
    static|dual|phases|fold) mode=hmx; export DORY_GRAPH=$1 ;;
    *) exit 2 ;;
esac
GGML_HEXAGON_PROFILE=1 run "$1-profile" "$mode" 4 --quick
for k in 4 1 2 3; do run "$1" "$mode" "$k" --quick; done
