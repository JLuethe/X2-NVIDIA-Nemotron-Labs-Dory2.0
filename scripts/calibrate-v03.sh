#!/usr/bin/env bash
# Short proxy calibration. The BF16 checkpoint is still the source for quantization.
set -euo pipefail
cd "$(dirname "$0")/.."
export DORY_IMATRIX_DIR=.local/v03
dir=$DORY_IMATRIX_DIR
mkdir -p "$dir"
echo '7f5f6ccdbeae3c09c3576bba0ef7c856b23b898fdd89747802bc6dee30367aa3  .local/v02/mixed/select.gguf' | sha256sum -c -
cat calibration/{corpus,extension}.txt > "$dir/corpus.txt"
if (($# == 0)); then set -- 1 2 3 4; fi
for k; do
    [[ $k =~ ^[1234]$ ]] || exit 2
    t=10
    if [[ $k == 1 ]]; then t=6; fi
    batch=11
    if ((k >= 3)); then t=6; batch=4; fi
    prev=()
    for ((i=0; i<11; i+=batch)); do
        python scripts/cool-run.py timeout -k 2 50 taskset -c "0-$((t-1))" .local/study/llama-imatrix \
            -m .local/v02/mixed/select.gguf -f "$dir/corpus.txt" -t "$t" -tb "$t" -c 128 -b 128 -ub 128 \
            --from-chunk "$i" --chunks "$batch" "${prev[@]}" --no-ppl --process-output \
            --override-kv "dory2.num_loops=int:$k,dory2.recurrent_kv_cache_mode=str:per_loop" \
            -o "$dir/tmp-$k-$i.gguf" > "$dir/im-$k-$i.log" 2>&1
        prev=(--in-file "$dir/tmp-$k-$i.gguf")
    done
    mv "${prev[1]}" "$dir/im-$k.gguf"
done
.local/bench-env/bin/python scripts/combine-imatrix.py --baseline > "$dir/im-check"
.local/bench-env/bin/python scripts/combine-imatrix.py
python - "$dir/imatrix.json" <<'PYTHON'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
if (report["shared"], report["fixed"]) != (157, 151) or any(
    counts[0] != 1408 for counts in report["counts"].values()
):
    raise ValueError("unexpected coverage for expanded calibration")
PYTHON
