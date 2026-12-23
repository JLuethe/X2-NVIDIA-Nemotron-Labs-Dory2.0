#!/usr/bin/env bash
# One-shot strict check on the next boot, using the installed v0.2 mixed control.
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
root=.local/v04/postboot
mkdir -p "$root"
boot=$(cat /proc/sys/kernel/random/boot_id)
if [[ ${1:-} == --arm ]]; then
    printf '%s\n' "$boot" > "$root/previous"
    exit
fi
[[ -s $root/previous ]] || { echo 'No pending check'; exit 0; }
[[ $(cat "$root/previous") != "$boot" ]] || { echo 'Waiting for a different boot'; exit 0; }
export DORY_MODEL=.local/v02/mixed/select.gguf DORY_CACHE=per_loop HTP_BUILD=rect-eight-dma
export GGML_HEXAGON_GDN_SELECT=2 DORY_UBATCH=64 GGML_HEXAGON_MBUF=128M,256M
export THREADS=4
# Ignore startup until the desktop user has the device ACL.
for i in {1..180}; do
    [[ -w /dev/fastrpc-cdsp && -r /dev/fastrpc-cdsp && -w /dev/dri/renderD128 ]] && break
    sleep 2
done
exec > "$root/check.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$root/exit-code"; echo "exit $rc"' EXIT
date -Is
python scripts/snapdragon.py > "$root/before.json"
if [[ ! -w /dev/fastrpc-cdsp || ! -r /dev/fastrpc-cdsp || ! -w /dev/dri/renderD128 ]]; then
    echo "Device access missing. Check permissions on /dev/fastrpc-cdsp and /dev/dri/renderD128 and rerun scripts/postboot.sh."
    exit 1
fi
[[ -s $DORY_MODEL ]]
mv "$root/previous" "$root/checked"
run_check() {
    python scripts/cool-run.py timeout -k 2 45 taskset -c 0-3 python scripts/snapdragon.py "$@"
}
# Benchmark mode never falls back. Keep stdout even if a later cycle fails.
for batch in {1..5}; do
    if ! run_check --reload rect --cycles 2; then
        python scripts/snapdragon.py > "$root/after.json"
        echo 'Strict reload failed. Inspect .local/v04/reload/rect.' >&2
        exit 1
    fi
done > "$root/reloads.jsonl"
run_check --reload hybrid > "$root/hybrid.jsonl"
for mbuf in 64M,128M 256M,512M; do
    GGML_HEXAGON_MBUF=$mbuf run_check --reload rect > "$root/buffer-$mbuf.jsonl"
done
python scripts/snapdragon.py > "$root/after.json"
echo 'Strict reload, hybrid and buffer checks passed'
bash scripts/check-prefill.sh
