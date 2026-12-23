#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
mkdir -p .local/v04
dir=$(mktemp -d .local/v04/last.XXXXXXXX)
echo "Logs in $dir"
export GGML_HEXAGON_GDN_SELECT=2 GGML_HEXAGON_OPTRACE=8192 GGML_HEXAGON_OPBATCH=32 GGML_HEXAGON_OPQUEUE=2
HTP_BUILD=rect-last-dma CHECK_REUSE=0 GGML_HEXAGON_PROFILE=3 python scripts/cool-run.py timeout -k 2 25 \
    scripts/check-rect.sh --last > "$dir/check.csv" 2> "$dir/check.log"
python - "$dir" <<'PY'
import csv, re, sys
from pathlib import Path
root = Path(sys.argv[1])
with (root / 'check.csv').open() as f:
    rows = list(csv.DictReader(f))
ops = [op for op in (root / 'check.log').read_text(errors='replace').split("profile-op ") if op.startswith("GATED_DELTA_NET")]
if len(rows) != 12 or len(ops) != 12:
    raise ValueError("missing operator records")
for i, op in enumerate(ops):
    base = 256 if i < 6 else 768
    cycles, start = map(int, re.search(r"cycles (\d+) start (\d+)", op).groups())
    for action in ("start", "stop"):
        tags = re.findall(r"HVX_COMP: thread \d+ info (\d+) " + action + r" (\d+)", op)
        actual = sorted(int(tag) for tag,t in tags if int(tag) >= 256 and (int(t)-start)%2**32 < cycles)
        if actual != list(range(base,base+96)):
            raise ValueError((i, action, actual))
    if rows[i]["max_state_error"] != rows[i%6]["max_state_error"]:
        raise ValueError("state mismatch")
print("12 cases passed")
PY
