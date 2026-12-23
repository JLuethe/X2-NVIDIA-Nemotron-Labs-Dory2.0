# Dedicated Dory decode worker for Hexagon v81

The [DSP patch](../../kernels/decode.patch) runs the three GDP steps of one Dory token in order. Each HVX worker alternates between two head buffers inside the existing VTCM allocation. DMA reads the next head while HVX updates the current head. FIFO order protects the previous state and output writes before a buffer is reused. Each head uses the existing eight-row arithmetic and its own 64 × 32 FP32 state.

Dispatch requires one sequence, 96 heads, three internal steps, one state slot and the eight-row selector. Other supported shapes retain the previous dispatch. Replay and indexed states retain their existing support checks. The public v0.2 builds and weights are unchanged.

## Measurements

Zenbook A16, ARM64 Linux, Snapdragon X2, v81. The control is the eight-row build with [overlapped DMA](../../kernels/overlap.patch).

| Measurement | Control | Dedicated |
|---|---:|---:|
| Median operator time | 77 µs | 64 µs |
| Median with FP16 inputs and fused state copy | 76.5 µs | 62 µs |
| One-loop generation | 28.43 tokens/s | 28.64 tokens/s |
| One-loop request | 437.54 ms | 434.83 ms |

[Operator timings](operator.json) cover four alternating trials of 24 three-step cases per build. Each trial contains six cases per combination of direct or staged inputs and ordinary or fused output. The staged checker uses FP16 inputs and FP32 output. The full model can use FP16 output. The median kernel time decreased 16.9%.

The [control](rect-overlap-htp-k1-quick.json) and [dedicated](rect-decode-htp-k1-quick.json) model runs used the v0.2 Q5/Q6 GGUF, four CPU threads on cores 0–3, per-loop KV, a 4,096-token context and a microbatch limit of 64. Both returned identical token IDs for one warm-up and two timed requests of 32 input and eight generated tokens. The 0.8% generation difference is too small to establish a sustained speedup.

[Accuracy checks](cases.csv) use a double-precision reference. Maximum absolute errors across 35 cases were 3.66e-8 for output and 2.93e-7 for state. The [dispatch trace](dispatch.csv) recorded paired start and stop tags for all 96 heads in 26 eligible cases and no dedicated tags in nine controls. Four transition cases added after timing carry state through 6 → 3 → 3 → 6 steps. The control and candidate produced the same reported errors.

**Device limitation.** FastRPC intermittently failed to map buffers on both builds. Two-loop startup failed, and four-loop timing was skipped. A repeat of the expanded test suite stopped in the control with a DSP queue read error. Later neither build could open a new CDSP session. The completed timings above use the initial suite. The expanded candidate trace and numerical checks completed separately. No device reset was attempted.

## Reproduce

Start with the [v0.2 setup](../v02/) and the local source checkout. Use the mixed variant for the matched benchmark. The decode build reuses the eight-row DSP build cache and creates the overlap control if missing.

```bash
./install.sh --mixed
bash scripts/build-decode.sh
bash scripts/check-decode.sh
bash scripts/bench-decode.sh 1
HTP_BUILD=rect-decode GGML_HEXAGON_MBUF=128M,256M DORY_UBATCH=64 ./dory --mixed 1
```

The checker verifies numerical tolerances and DSP dispatch before reporting timings. Trace tags 256–351 identify dedicated heads 0–95. The benchmark accepts loop counts as arguments. Use `HTP_BUILD=rect-overlap` for the control. Omit the environment overrides to return to the standard v0.2 runtime.
