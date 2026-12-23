# X2 reliability checks

These changes are in the source checkout. The downloadable v0.6 preview and GGUFs are unchanged. [Machine-readable results](checks.json)

## What failed

On the previous boot, Linux logged two failed unmaps on CDSP compute bank 2, for descriptors 35 and 38. The two-loop folded worker then reported a 2 MiB mapping failure on descriptor 38 with status 0x1a. The FastRPC library used here defines this as AEE_EALREADY. Its fastrpc_mmap_helper checks the domain map list by descriptor number. Its fastrpc_munmap removes the entry only after a successful unmap ioctl. The old Hexagon host ignored the unmap result, released its backing storage and allowed the descriptor number to be recycled. A duplicate entry explains that particular mapping failure. A descriptor number alone cannot establish identity across processes.

The later failure occurred in a fresh process before model loading. Two allocation calls succeeded, then INIT_CREATE returned ENOSPC. Linux 7.3.6-47-omarchy's fastrpc_internal_invoke uses idr_alloc_cyclic with invocation IDs 1 through 255. Exhaustion of that pool is one possible explanation. We have no trace of the failing kernel allocation or DSP return, so the source of ENOSPC remains unresolved. The prior 27 module references do not measure free invocation IDs. The updated diagnostic counts unmap errors separately, including the kernel's unusual spelling of unmmap.

## Changes

- The experimental host retains buffers whose unmap failed until the session closes and rejects subsequent graph execution. The interactive client starts one fresh worker for a stale map. A repeated failure falls back to CPU.
- Chat keeps one worker resident. Changing loop counts releases the old worker before loading the next one. This trades switching latency for fewer simultaneous sessions. The client replays the conversation on the new worker.
- After automatic fallback, the next request after 60 seconds retries the configured NPU mode. Use `/npu` to retry on the next turn immediately. Explicit CPU-only mode stays on CPU. A persistent kernel failure can still require administrative recovery.
- Dual, three-phase and folded graphs now restore the scheduler that owns the initial reservation before validating it. Memory reporting sums active and inactive scheduler arenas. The original warning remains enabled.

## Device access

From this checkout, run `sudo ./scripts/install-cdsp-access.sh` once to install a rule for the invoking account. It grants read/write ACL access to the non-secure CDSP node on add or change, preserving root ownership. It verifies the rule, reloads udev, triggers only that device and checks the resulting ACL. To remove it, delete `/etc/udev/rules.d/70-dory-cdsp.rules`, reload udev rules and remove the account ACL with `setfacl -x` or reboot.

## Measurements

Three consecutive one-loop loads each offloaded 53/53 layers, answered 42, and returned to zero visible same-user CDSP owners and zero driver references. With an injected session failure, real CPU inference returned 42. A manual retry moved the follow-up to a real NPU worker, which returned 43. A separate isolated test simulated an error after a successful unmap. The host retained the affected 2 MiB buffer and refused more graph work. These tests did not deliberately exhaust the kernel.

All three rebuilt graph variants matched the control's generated IDs on three four-loop requests each. HTP0 validated 22.8438 MiB and HTP0-HOST validated 2.0022 MiB in each variant. Those values refer to the primary scheduler alone.

## Reproduction on a prepared v0.7 checkout

```bash
mkdir -p .local/v08
source scripts/v07-common.sh
python scripts/cool-run.py timeout 60 taskset -c 0-3 bash scripts/build-dma.sh rect-guard
export HTP_BUILD=rect-guard-dma
python scripts/cool-run.py timeout -k 2 35 taskset -c 0-3 python scripts/check-reconnect.py >.local/v08/reconnect.log 2>&1
python scripts/cool-run.py timeout -k 2 35 taskset -c 0-3 python scripts/snapdragon.py --reload rect --cycles 3 --check-refs >.local/v08/cycles.jsonl
scripts/check-guard.sh
python scripts/cool-run.py timeout 48 taskset -c 0-3 python scripts/build-dual.py
python scripts/cool-run.py timeout 48 taskset -c 0-3 python scripts/build-dual.py --phases
python scripts/cool-run.py timeout 48 taskset -c 0-3 python scripts/build-graph.py --fold
for graph in dual phases fold; do DORY_GRAPH=$graph run "account-$graph" hmx 4 --quick; done
python scripts/report-recovery.py
./dory --x2-guard 4
```

### Administrative recovery

`python scripts/cdsp-recovery.py` only inspects the CDSP. The optional administrator-only `--restart` mode attempts to stop and start **the entire CDSP** via remoteproc. It can disrupt unrelated services, and platform support is unverified. It checks for open CDSP device descriptors and refuses a busy or offline device. The check cannot rule out a concurrent open or a kernel client. Only use this as a last resort with all accelerator workloads stopped. The restart sequence was tested with mocks only. After any reset verify device access and a real load. No live reset was performed.
