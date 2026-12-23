# Hexagon v81 gated delta update for Dory

This experimental implementation runs Dory's rectangular recurrent update on the Hexagon vector units. It uses the existing [2.52 GB GGUF](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF). No changes to tensor weights or the tokenizer are needed.

## Zenbook A16 measurements

| Loops | Hexagon build | Prompt tokens/s | Generated tokens/s | Combined ms |
|---|---|---:|---:|---:|
| 1 | Original | 353.79 | 29.43 | 871.53 |
| 1 | Rectangular | 402.86 | 34.60 | 752.05 |
| 2 | Original | 240.71 | 19.50 | 1,300.85 |
| 2 | Rectangular | 268.89 | 23.26 | 1,121.40 |

Median combined inference time fell about 14% at both settings in this short test. Each run used 128 prompt tokens and 16 output tokens. The fast build ran first at each loop count. Server startup and HTTP time are excluded.

All [34 numerical cases](../results/rect/errors.csv) passed. Maximum absolute error was below 0.00000005 for outputs and 0.0000004 for state. The [two-loop DSP trace](../results/rect/trace-example.txt) included 408 rectangular operation records across warm-up and two requests. All 48 answer strings matched the previous build, including the same wrong Python slice at one loop. These repeats of 12 questions do not establish accuracy on unseen tasks.

## Try it on Snapdragon X2

Start with the [standard CPU and fast Hexagon builds](../HEXAGON.md) and confirm that FastRPC can open the nonsecure CDSP device. From the project root, run the following commands.

```bash
scripts/build-rect.sh
scripts/check-rect.sh
HTP_BUILD=rect ./chat 2
```

Type `/quit` and start `HTP_BUILD=fast ./chat 2` to return to the original runtime. Both variants share the model file. The build copies the pinned source into a separate checkout, compiles a private GGML base library and pairs the modified host plugin with a uniquely named DSP library. The launcher selects these only for `HTP_BUILD=rect`.

To reproduce the complete comparison, run `scripts/test-rect.sh` without competing inference jobs. The script writes to `.local/results/rect/` unless you set `DORY_RESULTS`. It requires a working fast build for the control. Inspect [the recorded measurements](../results/rect/) and [summary](../results/rect/summary.json).

## Implementation

The [patch](hexagon-64x32.patch) applies to [shan18/llama.cpp at c7a2009](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521). It extends the existing Hexagon implementation by Yanzhao Wang, Max Krasnyansky and other ggml contributors, using the rectangular layout introduced by Shantanu Acharya. See the [upstream MIT notice](llama.cpp-LICENSE).

For each head, the DSP stores 32 rows of 64 floats. The HVX kernel processes four rows together. Each row spans two 128-byte vectors. The kernel applies the scalar decay, computes a prediction from the key, updates the state using the prediction error, and projects the updated rows onto the query. It scales by the inverse square root of the key width, 1/8. The output contains 32 values per head followed, after all tokens, by the final 2,048-float state per head.

The host checks shape and layout before scheduling. The patch reserves scratch space for the wider input, corrects state DMA strides and prevents square-only state and copy fusion. The CPU remains available for unsupported operations. The rectangular path handles scalar gates, one sequence, one final state, up to 96 matching heads and up to 4,096 internal steps per operation. Replay, indexed state, extra snapshots and other rectangular shapes stay outside this path. Dory expands each token into three internal steps, so that limit differs from the chat context length.

## Validation

- [The direct test](check.cpp) submits a graph to HTP0 and checks every output and final state element against a separate double-precision recurrence. It tests random and zero initial states, 1 and 96 heads, and lengths on both sides of the 16-step tile boundary. It rejects unsupported 128 × 32 and 97-head cases.
- The public graph API takes FP32. Identity repeat operations let Hexagon lower intermediate inputs to FP16. For these tests the input values are exactly representable in FP16. The state, gate and update coefficient remain FP32. The test fails on any nonfinite value or absolute error of 0.0001 or more.
- The Dory probe checks the actual DSP profile for `hvx-64x32-scalar`. Operation counts include warm-up. The 12 repeated prompts at each loop count check basic behavior, not reasoning accuracy on unfamiliar tasks.
- Timing uses four host threads, 128 input tokens and 16 generated tokens. Each variant runs one warm-up and three measured trials. The control is the fast Hexagon build with CPU fallback for the update. Both DSP builds disable link-time optimization.

Long conversations, broad task quality, battery use and sustained throughput remain to be tested before switching the default.
