#!/usr/bin/env bash
source "$(dirname "$0")/v06-common.sh"
GGML_HEXAGON_PROFILE=1 run square-profile square 4 --quick
for k in 4 1 2 3; do run square square "$k" --quick; done
run square-screen square 4 --count 12
