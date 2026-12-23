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
