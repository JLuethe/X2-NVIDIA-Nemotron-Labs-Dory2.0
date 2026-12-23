#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
mkdir -p .local/v03
dir=$(mktemp -d .local/v03/check.XXXXXX)
echo "Logs in $dir"
export GGML_HEXAGON_GDN_SELECT=2 GGML_HEXAGON_OPTRACE=65536 GGML_HEXAGON_OPBATCH=32 GGML_HEXAGON_OPQUEUE=2
for build in rect-decode rect-prefill; do
    for suite in prefill decode; do
        HTP_BUILD=$build CHECK_REUSE=0 GGML_HEXAGON_PROFILE=3 python scripts/cool-run.py timeout -k 2 25 \
            scripts/check-rect.sh "--$suite" > "$dir/$build-$suite.csv" 2> "$dir/$build-$suite.log"
    done
done
python scripts/report-prefill.py "$dir"
