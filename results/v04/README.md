# v0.4 work in progress

## Reliability checkpoint

The CDSP reported running. The boot journal contained 18 buffer mapping failures on compute bank 2. A fresh raw prefill checker allocated two buffers, then FastRPC INIT_CREATE returned ENOSPC before a model could load. No stale CDSP owner was visible. We cannot distinguish IOVA exhaustion from a DSP or driver resource failure using these observations.

[Ten CPU reloads](reloads.json) with v0.3 Q8 Head returned 42 for 17 + 25. Visible DMA inodes and module references stayed at 31 and 858 after each unload. The physical memory columns describe the Normal zone in /proc/buddyinfo, including bytes available in free blocks at least 2 MiB in size. These counters do not measure contiguous IOVA space.

Chat reuses one worker per active loop count. It checks server health before requests, releases workers on SIGTERM, and retries a failed warm worker once before CPU fallback. Mapping errors can select partial placement for that retry. Session creation failures skip directly to CPU. Seven mocked recovery and streaming tests passed. Device validation remains pending.

Run `python scripts/snapdragon.py` for passive diagnostics. To repeat the strict test on another boot, run `scripts/postboot.sh --arm` before reboot and `scripts/postboot.sh` afterward. It uses the v0.2 mixed control and never reboots the laptop itself. The check stops on the first failure. See `.local/v04/postboot/check.log`, `exit-code`, `reloads.jsonl` and `.local/v04/reload/`. The local one-time user service runs this automatically on the next boot. It waits for the user's device permissions.

## Local candidates

| Build | File bytes | Attention and recurrent projections |
|---|---:|---|
| Balanced | 2,835,993,504 | Q5_0 |
| Quality | 3,142,247,328 | Q6_K |
| Ultra | 3,952,137,120 | Q8_0 |

All were built directly from the BF16 export using the v0.3 matrix to isolate precision changes. The head, block 39 key and loop controls stay at Q8_0. See [build options](../../scripts/build-v04.sh). The [inventory](inventory.csv) ranks 774 tensors by sampled error from the previous pure control multiplied by block visit count at four loops. This is a screening heuristic. It does not measure task accuracy or error accumulation.

The new [calibration text](../../calibration/v4.txt) and [collection script](../../scripts/calibrate-v04.sh) are experimental. The 16-token BF16 and proxy probes are coverage checks only. An eight-token trial produced no entries because the collector requires at least 16 rows. Four-budget collection and the [CPU comparison](../../scripts/screen-v04.sh) remain incomplete. No new weights have been released.

## Resume

1. Review the post-boot logs. If strict reload and operator validation passed, run `bash scripts/bench-decode.sh 1 2 3 4`.
2. Finish calibration and the BF16 probe with `scripts/calibrate-v04.sh` and `scripts/calibrate-v04.sh bf16`. Each invocation regenerates the selected budgets. The checkpoint contains the complete first proxy budget, the first part of the second and both 16-token probe pairs for depths one and two.
3. Run `scripts/screen-v04.sh` for the full comparison. Use one workload at a time and retain the thermal guard.

## After the clean boot

The FastRPC module reference count dropped from 858 to zero. The CDSP reported running, but the temporary device ACL had been cleared. The first post-boot service timed out before a strict reload. Restore access for the current user with `sudo setfacl -m u:"$USER":rw /dev/fastrpc-cdsp` if the node is root-only. This grant expires on reboot. The updated check retains its pending marker if access is unavailable.

## Kernel and graph experiments

* The [experimental DSP and host patch](../../kernels/last-output.patch) implements a third-output-only decode path. The [Dory graph](../../kernels/last-output-model.patch) explicitly marks the operation when only the third GDP output is used. All three updates run. The new path skips two query dots and two output rows per head. It preserves the complete state write. Unmarked graphs retain all outputs. Both the host and v81 DSP built locally. The default build is unchanged.
* The [conditioning patch](../../kernels/condition.patch) constructs the frequency vector and budget embedding once per graph, sharing them across loops. Progress embeddings still vary.
* [Host arithmetic](rect-math.json) covered 1,024 two-head inputs over six steps with zero and random initial state. A zero-padded 64 × 64 state gave the same retained FP32 rows as the rectangular update. Packing two heads into a 64-row matrix requires two key columns and disjoint corrections. The largest state difference was 2.39e-7. This NumPy experiment provides no HMX timing or device validation.
* [Matched 16-token probes](activation-probe.csv) compare per-channel mean squares for 308 tensors at each depth. Median relative L2 differences between BF16 and v0.3 Q8 Head were 2.56%, 2.56%, 2.55% and 2.53% for one through four loops. The sample is too small to establish a general trend.
* Adaptive chat accepts `--policy fast`, `--policy balanced` and `--policy quality` or corresponding slash commands. The heuristic checks reasoning cues before output formatting. The explicit depth cap remains in effect.

Reproduction assumes the pinned local CMake unity build, v0.3 environment, prefill sources and eight-row build cache. The graph library is isolated under `.local/v04/graph`. Use the strict DSP checker before enabling the candidate in any server.

```bash
python scripts/test-route.py
python scripts/cool-run.py taskset -c 0-2 python scripts/build-graph.py
python scripts/check-graph.py
bash scripts/build-last.sh
bash scripts/check-last.sh
OPENBLAS_NUM_THREADS=1 .local/bench-env/bin/python scripts/test-rect-math.py
.local/bench-env/bin/python scripts/compare-activations.py
```
