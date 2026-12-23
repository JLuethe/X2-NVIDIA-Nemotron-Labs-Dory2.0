#!/usr/bin/env bash
# Full prompts with multiple DMA tiles. Refuse to time kernels that fail validation.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
bash scripts/check-prefill.sh
export DORY_MODEL=.local/v02/mixed/select.gguf THREADS=4 GGML_HEXAGON_GDN_SELECT=2 DORY_CACHE=per_loop
export GGML_HEXAGON_MBUF=128M,256M DORY_UBATCH=64
export DORY_RESULTS=.local/v03/prefill
mkdir -p "$DORY_RESULTS"
if (($# == 0)); then set -- 1; fi
for k; do
    [[ $k =~ ^[1234]$ ]] || exit 2
    for n in ${PROMPT_SIZES:-64 128 256 512}; do
    variants=(rect-eight-dma rect-decode rect-prefill)
    if ((k%2==0)); then variants=(rect-prefill rect-decode rect-eight-dma); fi
    for build in "${variants[@]}"; do
        HTP_BUILD=$build DORY_LOG=$DORY_RESULTS/$build-$k-$n.log GGML_HEXAGON_PROFILE=0 \
            python scripts/cool-run.py timeout -k 2 40 taskset -c 0-3 python scripts/x2.py htp --loops "$k" --bench --prompt-tokens "$n"
    done
    python - "$k" "$n" <<'PY'
import json
import os
from pathlib import Path
from statistics import median
import sys

ref = None
for build in ("rect-eight-dma", "rect-decode", "rect-prefill"):
    report = json.loads((Path(os.environ["DORY_RESULTS"]) / f"{build}-htp-k{sys.argv[1]}-bench-p{sys.argv[2]}.json").read_text())
    runs = [trial for trial in report["cases"] if not trial["warmup"]]
    signature = (report["model_sha256"], report["input"], [r["tokens"] for r in runs])
    if len(runs) != 3 or (ref is not None and signature != ref):
        raise ValueError("incomplete or mismatched trials")
    ref = signature
    print(build, "tokens", sys.argv[2], "median prompt ms", median(r["timings"]["prompt_ms"] for r in runs))
PY
    done
done
