# v0.4 work in progress

[Four-depth Hexagon results, CPU fallback analysis and HMX checks](hexagon.md)
## Reliability checkpoint

Before reboot, the CDSP reported running. The boot journal contained 18 buffer mapping failures on compute bank 2. A fresh raw prefill checker allocated two buffers, then FastRPC INIT_CREATE returned ENOSPC before a model could load. No stale CDSP owner was visible. We cannot distinguish IOVA exhaustion from a DSP or driver resource failure using these observations.

[Ten CPU reloads](reloads.json) with v0.3 Q8 Head returned 42 for 17 + 25. Visible DMA inodes and module references stayed at 31 and 858 after each unload. The physical memory columns describe the Normal zone in /proc/buddyinfo, including bytes available in free blocks at least 2 MiB in size. These counters do not measure contiguous IOVA space.

Chat reuses one worker per active loop count. It checks server health before requests, releases workers on SIGTERM, and retries a failed warm worker once before CPU fallback. Mapping errors can select partial placement for that retry. Session creation failures skip directly to CPU. Seven mocked recovery and streaming tests passed. Automatic recovery under a real device failure remains unverified.

Run `python scripts/snapdragon.py` for passive diagnostics. To repeat the strict test on another boot, run `scripts/postboot.sh --arm` before reboot and `scripts/postboot.sh` afterward. It uses the v0.2 mixed control and never reboots the laptop itself. The check stops on the first failure. See `.local/v04/postboot/check.log`, `exit-code`, `reloads.jsonl` and `.local/v04/reload/`. The local one-time user service runs this automatically on the next boot. It waits for the user's device permissions.

## Local candidates

| Build | File bytes | Attention and recurrent projections |
|---|---:|---|
| Balanced | 2,835,993,504 | Q5_0 |
| Quality | 3,142,247,328 | Q6_K |
| Ultra | 3,952,137,120 | Q8_0 |

All were built directly from the BF16 export using the v0.3 matrix to isolate precision changes. The head, block 39 key and loop controls stay at Q8_0. See [build options](../../scripts/build-v04.sh). The [inventory](inventory.csv) ranks 774 tensors by sampled error from the previous pure control multiplied by block visit count at four loops. This is a screening heuristic. It does not measure task accuracy or error accumulation.

The new [calibration text](../../calibration/v4.txt) and [collection script](../../scripts/calibrate-v04.sh) are experimental. The 16-token BF16 and proxy probes are coverage checks only. An eight-token trial produced no entries because the collector requires at least 16 rows. The expanded proxy run and CPU checks are described below. No new weights have been released.

## Resume

1. Select the [experimental RPC library](../../HEXAGON.md#x2-fastrpc-allocation-experiment) and run `bash scripts/bench-decode.sh 1 2 3 4`, `bash scripts/bench-last.sh`, then `bash scripts/bench-prefill.sh 1`. Summarize the matching runs with `python scripts/report-htp-v04.py`.
2. Reproduce the proxy matrix with `scripts/calibrate-v04.sh` and the paired short probes with `scripts/calibrate-v04.sh bf16`. Use `RESUME=1` only when all existing parts came from identical inputs and settings.
3. Run `scripts/screen-v04.sh` for the CPU comparison and `python scripts/leaderboard-v04.py` to tabulate completed pairs. Each job uses the thermal guard.

## After the clean boot

The FastRPC module reference count dropped from 858 to zero. The CDSP reported running, but the temporary device ACL had been cleared. The first post-boot service timed out before a strict reload. Restore access for the current user with `sudo setfacl -m u:"$USER":rw /dev/fastrpc-cdsp` if the node is root-only. This grant expires on reboot. The updated check retains its pending marker if access is unavailable.

After access was restored, v0.2 Select returned 42 on nine full offloads before the aggregate timeout. Driver references rose by three per load, reaching 27. The [experimental FastRPC patch](../../kernels/rpc-prime.patch) uses MSM PRIME for internal allocations when the DMA heap is inaccessible. It leaves the normal DMA heap path unchanged. Ten consecutive independent launches with this patch returned 42 with 53/53 layers offloaded. After each unload we observed 27 references, 23–24 visible DMA inodes and no CDSP owners. The ninth control unload missed the timeout, so its final count comes from the next passive reading. See [recorded samples](fastrpc.json). Both 64M,128M and 256M,512M buffer settings also passed. A two-layer hybrid run exceeded 20 seconds. A retry with DORY_NO_OP_OFFLOAD=1 and a 40-second limit passed, so we cannot isolate which change mattered. This is a short workaround test. It doesn't establish that the reference growth caused ENOSPC or rule out IOVA exhaustion.

[Five one-loop loads](loads.json) passed on the same eight-row build, including both published v0.3 files and the three local candidates. Each returned 42, offloaded 53/53 layers, and left the module count at 27. Full layer placement can still include host operations.

The [recovery check](../../scripts/check-recovery.py) injected a failed allocation at startup. The interactive worker retried once and loaded two layers on the physical device (57.64 MiB), returned 42 and released the device. We used DORY_NO_OP_OFFLOAD=1. This tests the recovery branch without exhausting the real allocator. From the same environment as the strict reload, run `DORY_NO_OP_OFFLOAD=1 python scripts/cool-run.py timeout -k 2 40 taskset -c 0-3 python scripts/check-recovery.py`.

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

## CPU and DSP measurements

The [paired CPU checks](pairs.json) compared the standard graph with the shared budget embedding and the marked GDP operator. At each depth, all three requests with a 32-token input and eight generated tokens produced identical IDs. Median request time changed by less than 0.5% for each depth. CPU ignores the DSP marker, so this checks the graph and token consistency only.

The [older four-loop DSP profile](profile.json) accounts for the interval from token embedding through the output projection for four single-token passes on the v0.1 eight-row build. Using device cycles and each pass's aggregate clock rate, median MLP projection time was 21.59 ms. Fused GDP input projections took 10.80 ms. The GDP state and output operator took 4.15 ms, and gaps between batches totaled 5.01 ms. Grouping uses the operator name and weight labels, so fused groups include their auxiliary work. The gaps include scheduling and CPU work. CPU-only operations and host transfer costs cannot be isolated from this trace.

## Calibration and precision allocation

The [expanded proxy run](imatrix.json) used v0.3 Q8 Head activations over 17 chunks of 128 tokens per depth. Every fixed tensor has 2,176 observations. Shared tensors have 2,176 through 8,704. A thermal stop at 78°C interrupted one batch. We excluded the partial file and used smaller batches for the rest of the fourth budget.

All four matrix variants normalize for loop visits before aggregation. Equal weighting averages the four mean squares. Deep uses weights 1, 1, 2, 2. Maximum takes the largest mean square per channel. The per-tensor rule selects maximum when the median channel coefficient of variation exceeds 0.20, then deep for the remaining shared matrices and equal for the remaining fixed matrices. It selected 43 maximum, 128 deep and 137 equal. These are candidate recipes. No accuracy winner has been established.

The [automatic allocation proposal](plan.json) starts with Balanced and selects 124 tensor promotions under a 3.2 GB budget. The [allocator](../../scripts/allocation-v04.py) samples up to eight rows per matrix and ranks reductions in channel-weighted reconstruction error per additional byte, using four-loop visit counts. The estimated 3,199,976,352 bytes exclude any changes in metadata and alignment. This is a proposed layout only.


## Exploratory quality and caching

The [four-prompt CPU screen](screen.json) gave the same scores for Balanced, Quality, Ultra, Q8, Q8 Head and Q8 Head with last-loop caching. All scored 0/4 at one loop and 2/4 at each higher depth. That leaves no evidence here for replacing the released weights. Q8 Head KV allocation grew from 96 to 240 MiB across depths with separate caches and stayed at 96 MiB with last-loop caching.

In the [CPU drafting trial](pairs.json), the two- and four-loop verifiers each accepted 10/10 proposed tokens across two timed requests. Median latency increased from 1,090 to 1,813 ms and 1,745 to 2,386 ms respectively. Drafting remains experimental.

## Short Hexagon comparisons

With the experimental FastRPC library, the dedicated prefill build and its decode control each passed 13 prompt cases and 35 decode cases, with matching error measurements. The largest output and state errors were 5.10e-8 and 3.77e-7 respectively, rounded up. Trace capture at 8,192 events per thread lost dispatch records from 48 steps onward. At 65,536 events the checker verified the expected head and tile tags, including the 192-step case. The marked last-output build also passed 12 operator checks.

The [paired timings](htp.json) use v0.2 Select, per-loop caching, four host threads and a 64-token microbatch. Each comparison checks identical prompt and output token IDs, including the warmup. Medians exclude the warmup. All tests started separate servers and ran sequentially. These are short measurements on one laptop.

| Loops | Overlap control, tokens/s | Dedicated decode, tokens/s |
|---:|---:|---:|
| 1 | 24.24 | 24.52 |
| 2 | 17.30 | 17.35 |
| 3 | 13.51 | 13.49 |
| 4 | 11.09 | 11.07 |

Decode used two measured requests with 32 input and eight generated tokens. The one-loop gain fell to about 0.3% at two loops and disappeared at greater depth. A separate one-loop comparison of the prefill control with the marked graph and last-output kernel gave 24.40 and 24.85 tokens/s respectively. The candidate changes both the graph and DSP code. This result cannot isolate the contribution of either change.

Prompt times below use one loop, three measured requests per build, and 16 generated tokens. Times exclude generation.

| Input tokens | Eight-row, ms | Decode build, ms | Prefill build, ms |
|---:|---:|---:|---:|
| 64 | 238.35 | 236.90 | 234.20 |
| 128 | 408.19 | 407.49 | 400.38 |
| 256 | 714.91 | 715.97 | 700.15 |
| 512 | 1,325.66 | 1,331.07 | 1,303.27 |

The dedicated prefill build reduced median prompt latency by 1.7–2.1% versus eight-row across these lengths. The order was fixed at one loop. Repeat with reversed order and higher loop counts before changing the default.
