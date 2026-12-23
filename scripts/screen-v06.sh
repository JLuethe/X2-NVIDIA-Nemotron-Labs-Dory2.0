#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (($#==0)); then set -- recurrent quality mixed; fi
for k in 1 2 3 4; do
    for variant; do
        python scripts/cool-run.py timeout -k 2 35 taskset -c 0-3 python scripts/screen-v06.py "$variant" "$k"
    done
done
