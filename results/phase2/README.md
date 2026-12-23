# Rectangular kernel timings

The [two-loop Hexagon probe](../rect/rect-htp-k2-2.json) produced [408 individual timings](timings.csv) on the Zenbook A16, including warm-up. Each invocation used 96 heads, eight HVX workers and 617,472 bytes of reported VTCM. The step count is the third query dimension inside the operation. It can differ from the number of user tokens.

| Stage | Steps | Calls | Minimum µs | Median µs | Maximum µs |
|---|---:|---:|---:|---:|---:|
| Decode | 3 | 136 | 74 | 75 | 89 |
| Warm-up | 6 | 68 | 125 | 127 | 141 |
| Prefill | 12 | 68 | 222 | 225 | 239 |
| Prefill | 15 | 68 | 273 | 276 | 289 |
| Prefill | 69 | 68 | 1,188 | 1,193 | 1,208 |

Stage labels follow the order of this trace. The first 68 calls precede both requests. Each 32-token prompt then spans 5 + 23 + 4 tokens at three steps per token, followed by two single-token passes. Each pass has 34 rectangular updates.

These device measurements include work inside the operation. They cannot separate DMA time from arithmetic, measure vector occupancy or predict end-to-end generation speed. The probe did not record power source. Repeat under controlled power before comparing variants.

Run from the project root after building the rectangular backend. The summary on stderr lists steps, call count, minimum, median and maximum microseconds.

```bash
HTP_BUILD=rect GGML_HEXAGON_PROFILE=1 THREADS=4 python scripts/x2.py htp --loops 2 --count 2
python scripts/profile-rect.py < .local/rect-htp-k2-2.log > .local/timings.csv
```

## Worker utilization and DMA

The [worker trace summary](workers.csv) uses the eight staged 96-head operator cases. At three internal steps (one Dory decode token), workers spent 62.2% of available cycles inside HVX compute regions and 24.4% with DMA pending outside compute. At 99 steps these shares were 94.3% and 4.2%. Focus on the short path first. These instrumented single samples measure worker duty, not hardware instruction issue or lane occupancy.

The existing prompt path already alternates two scratch buffers. At 16 steps one tile suffices and there is no overlap. At 17 steps, the next tile enters the queue before work on the first tile finishes. A DMA request was outstanding during 79.8% of worker cycles. Queue residency measures submission through dequeue, which can include already completed transfers. The outside-compute column bounds exposed queue time and cannot isolate physical bus latency.

The parser pairs events by worker and tag, unions overlapping transfers and checks each worker processed 12 heads per tile. Percentages use eight times the operation duration as denominator.

```bash
GGML_HEXAGON_PROFILE=3 scripts/check-rect.sh --extended >.local/extended.csv 2>.local/worker.log
python scripts/trace-rect.py <.local/worker.log
```

## HMX feasibility

The pinned solver requires a value width divisible by 64 for the chunked matrix path. Dory has 32 values per head. The HMX layout also assumes square state, so changing the dispatch predicate alone would risk incorrect indexing. Padding to 64 would double each head's state from 8 to 16 KiB. A viable experiment needs separate key and value strides, a 32-wide output store and an FP32 state comparison after every chunk. Keep HVX for the current model. No HMX speedup has been measured.

## Output projection fusion

In the pinned `src/models/dory2.cpp` at lines 315–329, the model selects only the last of three GDP steps, saves state, packs the selected output, applies the SiLU gate, normalizes groups, scales by the learned norm, then applies the dense output matrix. The rectangular worker owns one head. The projection consumes all heads. A direct matrix multiply inside that worker would skip required operations and need cross-worker reduction. A smaller candidate is to pack only the last step into the gate input after verifying that no other consumer needs the full sequence. Keep projection separate until a graph-level equivalence test covers those operations.

## Four and eight rows per update

The [eight-row patch](../../kernels/eight.patch) has [short device results](../recovery/) for an experiment on top of the compact layout. It uses the existing eight-way dot product for predictions and two four-way updates for the new state and output. Both modes share one binary. No change to the default build is proposed.

Run `bash scripts/eight.sh` after the reference build. It restricts DSP compilation to one job, runs the numerical checks in each mode and alternates measurement order over six trials. The [reporter](../../scripts/report-eight.py) checks all expected rows before reporting timing medians. The separate instrumented traces bracket state-input dequeue, input-tile dequeue and final output drain. The drain includes submission of the state write. These intervals include queue management and instrumentation overhead.

Read the input, state and drain columns as percentages of worker time. The uninstrumented comparison uses basic profiling only.

## Snapshot and synchronization probes

The experimental build also applies a [snapshot patch](../../kernels/snapshots.patch). For a single sequence, it permits up to four slots, bounded by the step count, with copy fusion disabled for multiple slots. Each slot is compared against the reference state at the corresponding step. The test then restores the oldest snapshot and takes three fresh steps. The four-slot test is separate from speculative decoding. A live decoder also needs consistent convolution history, KV positions and accepted tokens.

The base build supports `scripts/check-rect.sh --sync`. It emits numerical checks on stdout and `SYNC` lines on stderr with seed, steps, idle sync, async submit and completion wait in microseconds. A completion wait can include outstanding computation. The idle sync is the baseline for the cost of calling the API.
