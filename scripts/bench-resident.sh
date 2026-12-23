#!/usr/bin/env bash
source "$(dirname "$0")/v06-common.sh"
export DORY_GRAPH=resident DORY_TRACE_TABLE=1
for k in 4 1 2 3; do run pinned hmx "$k" --quick; done
run pinned-screen hmx 4 --count 12
