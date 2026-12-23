#!/usr/bin/env bash
# Stop before measuring speed if the DSP reference test or actual placement fails.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export THREADS=4 HTP_BUILD=rect
export DORY_RESULTS=${DORY_RESULTS:-.local/results/rect}
mkdir -p "$DORY_RESULTS"
unset GGML_HEXAGON_PROFILE
GGML_HEXAGON_PROFILE=1 scripts/check-rect.sh > "$DORY_RESULTS/errors.csv" 2> "$DORY_RESULTS/operator.log"
grep 'HTP0 profile-op GATED_DELTA_NET.*hvx-64x32-scalar' "$DORY_RESULTS/operator.log" |
    cut -d'|' -f4 | sort | uniq -c > "$DORY_RESULTS/types.txt"
grep -q '16 f16 x f16 x f16' "$DORY_RESULTS/types.txt"
grep -q '18 f32 x f32 x f32' "$DORY_RESULTS/types.txt"
GGML_HEXAGON_PROFILE=1 python3 scripts/x2.py htp --loops 2 --count 2
grep 'HTP0 profile-op .*hvx-64x32-scalar' .local/rect-htp-k2-2.log > "$DORY_RESULTS/rect.trace"
wc -l "$DORY_RESULTS/rect.trace"
for k in 1 2 3 4; do
    python3 scripts/x2.py htp --loops "$k"
done
for k in 1 2; do
    for variant in fast rect; do
        HTP_BUILD=$variant python3 scripts/x2.py htp --loops "$k" --bench
    done
done
python3 scripts/report-rect.py | tee "$DORY_RESULTS/summary.json"
