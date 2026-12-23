#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
mkdir -p .local/decode
out=$(mktemp -d .local/decode/check.XXXXXXXX)
echo "Decode logs in $out" >&2
unset CHECK_REUSE
export GGML_HEXAGON_GDN_SELECT=2 GGML_HEXAGON_OPTRACE=8192 GGML_HEXAGON_OPBATCH=32 GGML_HEXAGON_OPQUEUE=2
for build in rect-overlap rect-decode; do
    HTP_BUILD=$build GGML_HEXAGON_PROFILE=3 python scripts/cool-run.py timeout -k 2 16 scripts/check-rect.sh --decode >"$out/$build.csv" 2>"$out/$build.log"
done
for run in 1 2 3 4; do
    variants=(rect-overlap rect-decode)
    if ((run%2==0)); then variants=(rect-decode rect-overlap); fi
    for build in "${variants[@]}"; do
        sleep 1
        HTP_BUILD=$build GGML_HEXAGON_PROFILE=1 CHECK_REUSE=1 python scripts/cool-run.py timeout -k 2 12 scripts/check-rect.sh --decode >"$out/$build-$run.csv" 2>"$out/$build-$run.log"
    done
done
python scripts/report-decode.py "$out" | tee "$out/summary.json"
