#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/v07-common.sh"
for group in pipeline hmxdecode; do
    if [[ $group == hmxdecode ]]; then export GGML_HEXAGON_GDN_SELECT=3; fi
    GGML_HEXAGON_PROFILE=1 run "$group-profile" pipeline 4 --quick
    run "$group" pipeline 4 --quick
done
