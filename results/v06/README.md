# Snapdragon X2 preview and kernel experiments

The [Linux ARM64 preview](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0/releases/tag/v0.6-preview) packages the [tested v0.5 graph and plugin](../v05/) with a private FastRPC library. It uses the existing [v0.2 Select Q5/Q6 GGUF](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF). The experimental kernels and new quantizations below are separate.

## Try the packaged runtime

From this checkout on a compatible Snapdragon X2 ARM64 Linux system with v81 firmware and CDSP access, run the following commands. The installer verifies the archive and GGUF and uses an isolated directory. It downloads about 2.68 GB including the model. Set `DORY_SOURCE_GGUF` to the absolute path of an existing Select Q5/Q6 file to avoid downloading it again.

```bash
scripts/install-preview.sh
~/.local/opt/dory-x2-preview/dory --x2-preview 4
```

[Archive contents, dependencies and licenses](PREVIEW.md). The two-loop chat test answered 17 + 25 correctly on Hexagon. A separate launch with a deliberately missing FastRPC path retried on CPU and also answered 42. HMX prefill remains experimental because of the [measured recurrent-state error](../v05/#raw-operator-times-in-microseconds).

## Packed state–key products

The [probe](../../kernels/hmx-probe.cpp) resets its random seed for each width and uses 32 independent heads total. Each head multiplies a 32 × 64 FP16 state by 32 keys. The probe checks every diagonal result against a double-precision reference. Peak absolute error was 0.000079 in all three layouts.

| Heads per call | HMX calls | Total DSP time | Useful product fraction |
|---:|---:|---:|---:|
| 1 | 32 | 834 µs | 100% |
| 2 | 16 | 418 µs | 50% |
| 4 | 8 | 215 µs | 25% |

[Raw timings](pack.txt) include the first dispatch. The larger calls also calculate unused off-diagonal products. The integrated recurrence already batches independent heads inside one DSP operation. This isolated experiment cannot establish a decode speedup. Run `HTP_BUILD=rect-hmx-dma python scripts/cool-run.py timeout 15 taskset -c 0-3 scripts/check-hmx.sh` on the prepared build.

## Matched decode results

All four configurations use the same Select Q5/Q6 file, per-loop KV, four host threads, microbatch 64, queue depth eight and automatic HMX prefill. Each uses a 32-token prompt, one warmup and two eight-token timed trials. All generated token IDs matched at each depth. The control is a fresh run of the v0.5 views build. Rates are medians in tokens/s.

| Loops | Control | Packed tile experiment | Reused table | Fused squared ReLU |
|---:|---:|---:|---:|---:|
| 1 | 29.289 | 29.453 | 29.352 | 29.605 |
| 2 | 22.643 | 22.546 | 22.737 | 22.625 |
| 3 | 17.909 | 17.871 | 17.899 | 17.906 |
| 4 | 14.601 | 14.642 | 14.679 | 14.700 |

[Individual trials, model outputs and binary hashes](bench.json). We repeated the fused two-loop trial because local file verification overlapped the first attempt. The table uses the isolated repeat. The short measurements show no consistent winner across depths. No new kernel is enabled by default.

- The [packed HVX experiment](../../kernels/mv.patch) uses a signed nibble lookup for Q4_0 and requests two-tile unrolling for Q4_0, Q5_0, Q6_K and Q8_0. The backend already consumes repacked tiles. This test measures the combined change, without isolating the contribution of each format.
- The [conditioning experiment](../../kernels/resident.patch) retains the table within a graph allocation. A new graph or changed buffer triggers a fresh upload. We observed ten uploads including startup in each three-request test. The four-loop table is 4,376,576 bytes. The experiment does not establish persistent NPU residency across requests.
- The [squared ReLU store](../../kernels/square.patch) preserves FP16 rounding and fuses eligible single-token Q4_0 up projections. The [trace](fusion.json) shows 1,113 fused calls over 21 four-loop decode steps, with no separate ReGLU in those steps. Median projection time was 10.55 ms versus 10.80 ms plus 0.13 ms for ReGLU in the [earlier trace](../v05/profile.json). Both the table and fusion experiments passed 12 of 12 short four-loop checks.
- The [scratch layout](../../kernels/vtcm.patch) reuses the state–key product buffer for the intra-chunk output after its last read. The eight-worker HMX allocation fell from 2,975,744 to 2,910,208 bytes. All 59 reported error rows matched the original build byte for byte in each of three modes, including HVX fallbacks. [Allocation comparison](vtcm.json). This saves scratch space without resolving HMX rounding drift.

## Quantization

We built both candidates from BF16 with the same [expanded importance matrix](CALIBRATION.md). Recurrent promotes selected projections in blocks 14–37 to Q6_K. Quality extends that policy outside the shared block and uses Q5_0 for embeddings and MLP down projections. Both keep the output head and the block 39 attention key at Q8_0.

| CPU model | Size in decimal GB | 1 loop | 2 loops | 3 loops | 4 loops |
|---|---:|---:|---:|---:|---:|
| Select Q5/Q6 | 2.65 | 5/7 | 6/7 | 6/7 | 6/7 |
| Recurrent | 2.84 | 5/7 | 6/7 | 6/7 | 6/7 |
| Quality | 3.14 | 5/7 | 6/7 | 6/7 | 6/7 |

[Answers, format counts and hashes](quality.json). All three matched archived BF16 scores of 4/5 at one loop and 5/5 at each higher depth on the first five questions. A new BF16 run reached the short-test limit. The additional two questions have reference answers only. Every candidate missed the multistep arithmetic question and passed the Python slice repair. This small development set gives no evidence that either larger file improves accuracy. The public model selection stays unchanged.

## Reproduction

Start with the [v0.5 setup](../v05/#reproduction-on-this-x2) and original operator CSVs. Run these separately on the X2. The calibration steps also require the v0.4 matrices, v0.3 Q8 Head, BF16 source and project quantizer.

```bash
scripts/build-mv.sh
scripts/bench-mv.sh
python scripts/cool-run.py timeout 36 taskset -c 0-3 python scripts/build-graph.py --resident
scripts/bench-resident.sh
scripts/build-square.sh
scripts/bench-square.sh
scripts/build-vtcm.sh
scripts/test-vtcm.sh
python scripts/report-v06.py
scripts/calibrate-v06.sh
scripts/quantize-v06.sh
scripts/screen-v06.sh
OPENBLAS_NUM_THREADS=1 python scripts/cool-run.py timeout 35 taskset -c 0-3 .local/bench-env/bin/python scripts/quality-v06.py
python scripts/calibration-package.py
```

Further work includes physical memory bandwidth counters, per-format projection tuning, integrating packed HMX heads into the full recurrence, improving FP16 accuracy, persistent prompt and decode graphs, DMA scheduling, and low-rank adapter and normalization fusion. No sustained runs were performed.
