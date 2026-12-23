#!/usr/bin/env bash
# Build an isolated test plugin. Report one synthetic unmap failure AFTER
# the real unmap succeeds, so no device allocation is deliberately leaked.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/v07-common.sh
out=.local/v08/guard-test
mkdir -p "$out"
sed -e 's|out=$base/rect-guard-dma|out=$base/rect-guardtest-dma|' \
    -e '/^htp=\$src\/src\/ggml-hexagon/a sed -i "/int rc = fastrpc_munmap/a\\        static std::atomic<bool> fired{false}; if (!rc \&\& !fired.exchange(true)) rc = -991;" "$htp/ggml-hexagon.cpp"' \
    -e 's|^cd .*dirname.*|cd "$PWD"|' scripts/build-dma.sh >"$out/build.sh"
python scripts/cool-run.py timeout -k 2 60 taskset -c 0-3 bash "$out/build.sh" rect-guard
export HTP_BUILD=rect-guardtest-dma GGML_HEXAGON_OPBATCH=32 GGML_HEXAGON_OPQUEUE=2
rc=0
python scripts/cool-run.py timeout -k 2 20 taskset -c 0-3 scripts/check-rect.sh --hmx >"$out/cases.csv" 2>"$out/run.log" || rc=$?
grep 'FastRPC stale map fd=.*rc=-991' "$out/run.log"
grep 'FastRPC stale map requires fresh worker' "$out/run.log"
[[ $rc != 0 && $rc != 124 ]]
