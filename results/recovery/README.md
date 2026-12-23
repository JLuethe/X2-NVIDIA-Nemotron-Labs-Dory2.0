# Short Snapdragon X2 checks

Zenbook A16, Linux, external power, v81, llama.cpp `c7a2009584dce855eb7dece379010e89f1ceb521`. These measurements use the released preview unless a calibration variant is named.

## Full layer offload

The original rectangular plugin failed to allocate 1,071,058,688 bytes with about 35 GB available RAM. Smaller buffer caps had also failed. The system DMA heap was inaccessible to this user. Free system RAM alone cannot establish the usable FastRPC allocation limit. Neither a fixed limit nor fragmentation was proven.

The [MSM PRIME build](../../HEXAGON.md#fastrpc-allocation-failures) mapped a 1,071,644,672-byte buffer without elevated permissions. Both runs showed 53/53 layers offloaded, 2,196.06 MiB of HTP0 model buffers and 216 MiB of HTP0-HOST buffers. Some operations can still execute on CPU. The runtime uses the generic word GPU in its layer count. The command, device buffers and DSP profiles identify Hexagon.

* [One loop](rect-htp-k1-bench.json) ran one warm-up and three 128-input/16-output trials. Medians were 365.10 prompt and 28.93 generated tokens/s. Peak sampled temperature was 50°C.
* [Four loops](rect-htp-k4-2.json) returned 42 and 91. The profile included 672 rectangular HVX calls including warm-up. The peak sample was 45.7°C.

## Four versus eight rows

Run `bash scripts/eight.sh --quick` after the rectangular build. The rootless Podman build uses taskset inside the container. Both modes share one compact DSP binary with LTO off. Mode 1 selects four rows and mode 2 selects eight. Each passed 14 snapshot/restore, 24 batching/copy and 10 extended checks. Across these CSV files maximum absolute errors were 7.14e-8 or less for outputs and 5.63e-7 or less for state. This short run skips the 1,915-case stress suite.

[Six trials per mode](summary.json) alternated order. The table shows median operator time in microseconds. Three internal steps represent one Dory decode token.

| Steps | Four rows | Eight rows |
|---:|---:|---:|
|1|52|50|
|3|82|76|
|15|283.5|256|
|16|300.5|271|
|17|326.5|295|
|33|597.5|530.5|
|48|843|748.5|
|99|1702.5|1517.5|

At three steps the median decreased 7.3%. At 99 steps it decreased 10.9%. These are kernel measurements. End-to-end speedup remains unmeasured.

The [eight-row full-model check](rect-eight-dma-htp-k4-2.json) also returned 42 and 91 at four loops with 672 profiled rectangular calls and a peak sample of 45.5°C. Run `HTP_BUILD=rect-eight-dma GGML_HEXAGON_GDN_SELECT=2 THREADS=2 GGML_HEXAGON_PROFILE=1 python scripts/cool-run.py python scripts/x2.py htp --loops 4 --count 2` after building both plugins.

For the separate level-3 worker traces, the default allocation failed. The MSM plugin allocated the 427,778,048-byte trace buffer. At three steps the [four-row](workers-1.csv) and [eight-row](workers-2.csv) traces respectively show 5.32% and 5.63% input dequeue, 6.83% and 6.38% state dequeue, 10.25% and 10.35% output drain. These single samples include queue and tracing overhead. The percentages describe worker time.

```bash
python scripts/cool-run.py bash scripts/build-dma.sh rect-eight
for mode in 1 2; do
    HTP_BUILD=rect-eight-dma GGML_HEXAGON_PROFILE=3 GGML_HEXAGON_GDN_SELECT=$mode \
        python scripts/cool-run.py scripts/check-rect.sh --extended 2>".local/trace-$mode.log"
    python scripts/trace-rect.py <".local/trace-$mode.log"
done
```

## Four-loop drift

The [earlier BF16 reference](../phase1/answers.json) answered 5 for the length of "otter". A fresh BF16 attempt reached its short timeout, so the comparison uses that saved answer. The [new greedy probes](drift.json) use per-loop caching and record top-five token log probabilities. Each cell below shows CPU / rectangular Hexagon with MSM.

| Model | Python length | Apples remaining |
|---|---|---|
| Preview | 4 / 4 | 20 / 20 |
| Conventional | 5 / 5 | 20 / 20 |
| Combined V2 | 5 / 5 | 20 / 20 |

Both preview backends favored 4 over 5. The earlier fast backend chose 5. The change appears sensitive to weights and execution path. Two prompts cannot establish general parity. The one-loop [11/12 versus 10/12 result](../overnight/variants.json) still stands.

The [screen](weighted.csv) compares each calibration variant to BF16 on eight evenly spaced rows of each of 308 collected matrices. It weights squared reconstruction error and reference power by four-loop input-channel energy, then takes the square root of their ratio. The largest increases for combined V2 were output.weight and blk.39.attn_k.weight. The largest decreases were block 37's attention gate and value matrices. This ranks candidates for controlled precision changes. It cannot identify which tensor caused an answer to change.

```bash
for variant in preview conventional combined-v2; do
    for device in cpu rect; do
        python scripts/cool-run.py python scripts/drift.py "$variant" "$device"
    done
done
python scripts/cool-run.py .local/bench-env/bin/python scripts/weighted-error.py
```

## Temperature control

The study, row comparison and calibration scripts use [cool-run.py](../../scripts/cool-run.py). Wrap individual jobs as above to share the same project lock. The supervisor waits up to 30 seconds for the hottest monitored SoC zone to drop below 65°C. It checks CPU, NSP, GPU, DDR and QMX zones at roughly 250 ms intervals, stops the process group at 78°C and fails if no readings are available. Peripheral sensors caused blocking reads during initial tests. The independent 85°C system cutoff remains in place. Jobs outside this wrapper do not acquire its lock.
