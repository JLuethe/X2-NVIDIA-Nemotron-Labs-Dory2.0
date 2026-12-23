# Short X2 decode and fusion experiments

On an ASUS Zenbook A16 running Linux ARM64, the largest improvement came from moving fixed loop features out of the per-token graph. The [measurements](features.json) used v0.2 Select, the experimental PRIME library, per-loop KV, a 64-token microbatch and four host threads. The public weights and default kernel are unchanged.

## Generation speed

| Loops | Prefill build | Last output | Cached features throughout | Cached features during decode | Decode plus fused gate and MLP |
|---:|---:|---:|---:|---:|---:|
| 1 | 24.33 | 24.42 | 27.46 | 27.16 | 27.16 |
| 2 | 17.29 | 17.54 | 20.74 | 20.70 | 20.76 |
| 3 | 13.53 | 13.65 | 16.12 | 16.36 | 16.21 |
| 4 | 11.09 | 11.23 | 13.12 | 13.07 | 13.21 |

Values are median generated tokens/s after one warmup, with two timed completions of eight tokens from the same 32-token prompt. The comparison checks all output IDs including warmup against the same-depth control. At four loops the last-output, decode-only feature and fused builds each answered four additional [smoke prompts](../../scripts/prompts.json) correctly. These probes cannot establish broad accuracy or sustained throughput.

Caching features throughout increased four-loop prompt time from 469 to 547 ms. Restricting this change to single-token graphs restored prompt time to 472 ms. The fused build took 470 ms and reduced median whole-request time from 1,094 to 1,001 ms. The extra fusion changed throughput by roughly 1% or less in these trials. Use the simpler decode-only version for further evaluation.

## Four-loop overhead

The older eight-row trace showed about 5 ms between batches. On the newer last-output graph, the scheduler listed ARANGE, COS and SIN on CPU. They construct frequencies and cyclic embeddings from fixed model parameters and the loop budget. Each transition can split DSP execution. The [graph patch](../../kernels/features.patch) computes this table once per graph and refreshes its input buffer on reuse. The [decode-only patch](../../kernels/decode-features.patch) keeps the original prompt path. Learned projections remain on device.

The pinned Hexagon backend already caches prepared nodes by the most recent graph UID. Alternating graph splits can displace that entry. Keeping the decode graph together allows reuse without retaining pointers into expired graphs. The runtime reported graph reuse. We did not directly instrument cache hits.

| Profiled configuration | DSP batches per decode token | Median summed interval between batches |
|---|---:|---:|
| Last output | 7 | 3.500 ms |
| Cached features, 2,048 operations per batch | 2 | 0.121 ms |
| Cached features, 4,096 operations per batch | 1 | 0 ms by construction |
| Decode features plus fused gate and MLP | 2 | 0.119 ms |

Separate instrumented runs covered 21 single-token passes each. Intervals use DSP cycle timestamps between successive OPBATCH records, converted with the aggregate cycle rate of each token. They include scheduling and synchronization. They cannot isolate FastRPC ioctl latency or explain the entire speedup. Counts describe DSP queue submissions. CPU nodes counted across the fused trace include prompt execution.

With profiling disabled and features cached throughout, the default queue depth of eight gave 13.12 tokens/s. Limiting the queue to one gave 13.23. Allowing a single wider batch gave 12.91. These short runs show no clear benefit to increasing queue concurrency or batch capacity. The two-batch path retains the existing asynchronous queue.

## Kernel validation

- The four-loop fused trace recorded 56 GATED_DELTA_NET+CPY operations per decode token. The existing rectangular state-write fusion remained active.
- The [GLU backend patch](../../kernels/glu.patch) combines gating and 384-element RMS normalization. The [model patch](../../kernels/glu-model.patch) uses ReGLU with identical inputs for squared ReLU. The trace counted 56 fused gate/normalization operations and 53 ReGLU operations per decode token. Raw one- and 16-token checks against scalar math had peak absolute errors of 1.49e-6 in FP32 and 0.00479 in FP16, rounded up.
- The [HMX prototype](../../kernels/hmx-probe.cpp) multiplies a 32-row, 64-column state by 32 keys. The two-head experiment stacks states and keys and checks the diagonal blocks. Both modes ran four changing inputs on HMX. Peak absolute error was 7.90e-5 against a double accumulator. Initially treating the changing state as a reusable weight produced errors up to 0.211. Marking the buffer for computation selected the flat HMX path and fixed the repeated-update probe. Packed mode computes unused cross-head products. The probe covers the state–key term only. No HMX recurrent speedup is claimed.

## Reproduce

Use the [X2 source environment](../../HEXAGON.md), the last-output build, the private PRIME library and the v0.2 Select control. Each benchmark script serializes active runs using the thermal guard. The graph builds need the existing unity cache.

```bash
for flag in --features --decode-features --glu; do
    python scripts/cool-run.py timeout -k 2 40 taskset -c 0-3 python scripts/build-graph.py "$flag"
done
bash scripts/build-glu.sh
python scripts/cool-run.py timeout -k 2 15 taskset -c 0-3 scripts/check-hmx.sh
bash scripts/bench-last.sh
bash scripts/bench-features.sh
bash scripts/bench-features.sh --trace
bash scripts/bench-features.sh --decode-only
bash scripts/bench-features.sh --glu
bash scripts/bench-features.sh --questions
python scripts/report-features.py
```

Use only matched host and DSP binaries from the GLU build. The host attaches the RMS parameters and the patched DSP consumes them. A stock DSP would omit the normalization.
