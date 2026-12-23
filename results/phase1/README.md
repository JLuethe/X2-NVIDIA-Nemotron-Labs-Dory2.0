# Phase 1 validation on Snapdragon X2

The [64 × 32 kernel](../../kernels/) passed all 1,915 stress cases and eight FP16 rounding checks. The scheduler sent both unsupported shapes to the CPU. **The new prompts exposed differences between builds**, so the original 48 matching answers should be read as a result for that particular prompt set.

## Kernel accuracy

[Raw stress results](stress.csv) · [Rounding and fallback results](extended.csv) · [Hexagon trace](profile.txt) · [Reference code](../../kernels/check.cpp)

Each row reports the largest absolute difference from a separate double-precision recurrence. The test rejects nonfinite results and differences of 0.0001 or more. The output and final state have separate checks.

| Workload | Cases | Largest output error | Largest state error |
|---|---:|---:|---:|
| Random seeds, 1–96 heads, 1–65 steps | 1,000 | 5.97e-8 | 6.32e-7 |
| DMA boundaries, one head | 767 | 7.88e-8 | 6.42e-7 |
| Consecutive updates, 96 heads | 128 | 4.91e-8 | 7.56e-7 |
| Value amplitude 1e-7 | 10 | 5.05e-15 | 4.70e-14 |
| Value amplitude 128 | 10 | 6.06e-6 | 5.55e-5 |
| FP16 rounding | 8 | 5.24e-8 | 3.74e-7 |
| CPU fallback | 2 | 6.03e-9 | 4.34e-8 |

- The random tests alternate direct FP32 inputs and exactly representable FP16 intermediates. They start with zero or random state. The amplitude sweep changes only the value input with zero initial state.
- The boundary sweep covers each multiple of 16 through 4,096 and both neighbors within the supported range. These are internal update lengths.
- The DSP and reference each carry their own state through 128 chunks of three updates. Maximum state error went from 3.48e-8 after the first chunk to 3.16e-7 after 384 updates, with a peak of 7.56e-7.
- Eight additional tests send unrounded FP32 query, key and value inputs through Hexagon's FP16 conversion. The reference rounds those three inputs in software before computing. This checks agreement with FP16 semantics. It does not estimate the quality cost of reduced precision.
- The scheduler checks require CPU placement for a 128 × 32 state with one head and a 64 × 32 state with 97 heads. Both use one step and random initial state.

## Development prompts

Four new prompts ran at each loop count. The [raw answers](answers.json) use strict matching after trimming whitespace. The fast control and rectangular candidate use identical X2 weights. BF16 runs on the CPU. All use greedy decoding, reasoning disabled, per-loop KV, a 4,096-token context, one slot and a 24-token answer limit.

| Build | Exact answers | Matches with rectangular |
|---|---:|---:|
| BF16 | 12/16 | 14/16 |
| Fast | 11/16 | 14/16 |
| Rectangular | 11/16 | 16/16 |

All three builds missed the last three characters of `AC-174` at every loop count. At two loops BF16 answered `4` and both X2 builds answered `74.`. The correct answer is `174`.

For `len("otter")`, BF16 always gave the correct answer of 5. Fast gave 4 at three loops and rectangular gave 4 at four loops. Repeat this case and inspect the competing token scores before attributing a cause. Four prompts cannot establish a quality ranking.

For the rectangular build, both two-turn code-word conversations succeeded at every loop count (8/8). A fresh conversation answered NONE each time (4/4). The client replayed chat history with prompt caching disabled. Persistent server cache restoration remains untested.

## One-hour stability test

On December 22, 2026, the [two-loop test](../../scripts/soak.py) completed **9,573 requests in 3,600.1 seconds** with zero request failures and zero changes from each prompt's first answer. The rectangular Hexagon build produced 28,719 completion tokens, averaging 7.98 completion tokens per second including prompt processing and HTTP overhead.

| Elapsed minutes | Requests in interval | Completion tokens/s | Highest sampled system temperature |
|---|---:|---:|---:|
| 0–15 | 2,374 | 7.91 | 86.9 °C |
| 15–30 | 2,400 | 8.00 | 55.6 °C |
| 30–45 | 2,402 | 8.01 | 61.7 °C |
| 45–60 | 2,397 | 7.99 | 62.5 °C |

The [sample log](hour.jsonl) contains the first request and one checkpoint per minute for 60 minutes. Each temperature is the hottest readable system sensor at that instant. The CPU was also running the BF16 comparison at the start, so the readings cannot be attributed to the NPU alone.

The server cycled through four short prompts in a single slot. One answer was consistently wrong. It returned `74.` for the last three characters of `AC-174`. The test measures repeatability under this workload. Long conversations and simultaneous users remain untested.

## Reproduce

Use the [Hexagon setup](../../HEXAGON.md) and [rectangular build](../../kernels/README.md). The tests ran with external power on the Zenbook A16, kernel revision c392419 and llama.cpp c7a2009584dce855eb7dece379010e89f1ceb521. See [GGUF hashes](sha256.txt).

```bash
scripts/check-rect.sh --stress > .local/stress.csv
GGML_HEXAGON_PROFILE=1 scripts/check-rect.sh --extended > .local/extended.csv 2> .local/extended.log
python scripts/phase1.py bf16
python scripts/phase1.py fast
python scripts/phase1.py rect
python scripts/soak.py
```

The Python tests start private loopback servers on temporary ports. Results go to `.local/phase1/`. The hour test repeats the four prompts at two loops. It logs cumulative request failures, changes from the first response per prompt, completion tokens per wall second including prefill, and the hottest readable system thermal zone at each sample. That reading can include CPU heat. The start overlapped the BF16 checks.
