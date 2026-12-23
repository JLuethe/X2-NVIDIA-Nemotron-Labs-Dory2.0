#!/usr/bin/env bash
# Run sequentially in a CPU-limited user unit. Each matrix probe can resume.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${DORY_GUARDED:-} != 1 ]]; then exec python scripts/cool-run.py bash scripts/study.sh "$@"; fi
mkdir -p .local/study
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=.local/bench-env/bin/python
HTP_BUILD=rect scripts/check-rect.sh --sync >.local/study/sync.csv 2>.local/study/sync.log || echo "Sync probe needs investigation" >&2
bash scripts/transfer.sh >.local/study/transfer.csv 2>.local/study/transfer.log || echo "Transfer probe needs investigation" >&2
if ! bash scripts/eight.sh >.local/study/eight.log 2>&1; then echo "Row comparison needs investigation" >&2; fi
if [[ -s .local/study/im-4.gguf ]]; then
    if "$py" scripts/combine-imatrix.py; then
        bash scripts/build-calibrated.sh || echo "Calibrated build needs investigation" >&2
    fi
fi
"$py" scripts/sensitivity.py >.local/study/sensitivity.tmp && mv .local/study/sensitivity.{tmp,csv}
bash scripts/kl.sh || echo "KL probe needs investigation" >&2
python scripts/matrix.py cpu-cache cpu-quality cpu
for device in rect cpu; do
    if python evaluation/run.py --device "$device"; then
        python evaluation/report.py .local/study/eval/"$device"-k?.jsonl >".local/study/eval/$device-summary.json"
    else
        echo "Incomplete evaluation for $device" >&2
    fi
done
