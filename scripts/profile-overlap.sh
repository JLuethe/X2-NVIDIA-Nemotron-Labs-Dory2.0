#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export GGML_HEXAGON_GDN_SELECT=2
dir=.local/v02/overlap
mkdir -p "$dir"
for run in 1 2 3 4; do
    variants=(rect-overlap rect-eight-dma)
    if ((run%2==0)); then variants=(rect-eight-dma rect-overlap); fi
    for build in "${variants[@]}"; do
        prefix=$dir/$build-$run
        HTP_BUILD=$build GGML_HEXAGON_PROFILE=1 CHECK_REUSE=$((run>1)) python scripts/cool-run.py timeout -k 2 12 scripts/check-rect.sh --extended >"$prefix.csv" 2>"$prefix.log"
    done
done
python - <<'PY'
import csv, re, json
from pathlib import Path
from statistics import median
out={}
for b in ['rect-eight-dma','rect-overlap']:
    times=[]
    for run in range(1,5):
        p=Path(f'.local/v02/overlap/{b}-{run}')
        rows=list(csv.DictReader(p.with_suffix('.csv').open()))
        if len(rows)!=10 or any(not 0<=float(r[f])<1e-4 for r in rows for f in ('max_state_error','max_output_error')):
            raise ValueError(p)
        logs=[l for l in p.with_suffix('.log').read_text().splitlines() if 'profile-op GATED_DELTA_NET' in l]
        if len(logs)!=8 or '64:96:3:1 ' not in logs[1] or 'hvx-64x32' not in logs[1]:
            raise ValueError(p)
        times.append(int(re.search(r'usec (\d+)',logs[1])[1]))
    out[b]=dict(us=times,median=median(times))
print(json.dumps(out,indent=2))
PY
