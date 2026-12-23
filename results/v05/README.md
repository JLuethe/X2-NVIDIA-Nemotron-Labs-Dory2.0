# Experimental Dory X2 runtime

These tests use the [v0.2 Select Q5/Q6](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/Dory2.0-4B-X2-Select-Q5-Q6-v0.2.gguf) GGUF installed by `./install.sh --mixed`, per-loop KV, four host threads, a 64-token microbatch, the private PRIME allocator and the v0.4 fused graph on a Snapdragon X2. The installed default and public GGUF files are unchanged.

## Short on-device results

Run `./dory --x2-preview 4` from the prepared checkout. This opt-in launcher selects the combined graph at the requested depth.

| Loops | v0.4 HVX control | Automatic HMX prefill | Plus learned table | Plus tensor views | Target |
|---:|---:|---:|---:|---:|---:|
| 1 | 27.41 | 27.30 | 29.48 | 29.23 | 30 |
| 2 | 20.86 | 20.95 | 22.44 | 22.75 | 23 |
| 3 | 16.14 | 16.16 | 17.81 | 18.11 | 18 |
| 4 | 13.19 | 13.42 | 14.52 | 14.80 | 15 |

[Generation measurements](bench.json) are tokens per second from two timed trials after one warmup. Each used the same 32 input tokens and eight generated tokens. Prompt caching was disabled. The original v0.4 graph ran on the same freshly compiled plugin with mode 2 for the control. Every depth used its own reference tokens. The fixed prompt is too small to establish sustained performance.

At four loops, prompt time changed from 470.88 ms on the control to 434.12 ms with automatic selection, then 413.27 ms with learned conditioning and views. Whole-request time fell from 1,002.6 to 887.2 ms. HMX runs during prefill. Most of the decode speedup comes from the learned table. The one-loop views result was slightly slower than the learned table alone. We use one combined preview across depths to simplify testing.

All eight generated token IDs matched the corresponding control in every timed trial. On a separate four-loop check, the control, optimized HVX and automatic builds each answered 12 of 12 short questions correctly. Median request times were 866, 811.75 and 789 ms respectively. These checks cover a small sample of arithmetic, code, extraction and formatting. Broader BF16 comparisons remain open.

## Rectangular GDP on HMX

The [backend patch](../../kernels/hmx-rect.patch) adapts the pinned llama.cpp chunked gated delta network to a 64-key, 32-value state. It keeps the external cache rectangular and performs state–key, state–query, intra-chunk correction and final state products with HMX. Existing HVX workers apply decay and gates, pack tiles, accumulate the state in FP32 and overlap work with the HMX queue. Each head owns its own state and products. We avoid the cross-head products of the earlier stacked matrix probe.

Both experimental paths retain a 64-wide VTCM layout. Mode 3 fills unused lanes with zeros. Mode 4 also omits the unused value tile in HMX products and skips the second state row tile during accumulation. Neither reduces the allocated scratch layout. The extra work of clearing unused lanes can offset savings from issuing fewer tile products.

### Raw operator times in microseconds

| GDP steps, 96 heads | HVX | Padded HMX | Reduced HMX tiles | Automatic |
|---:|---:|---:|---:|---:|
| 3 | 62 | 62 | 61 | 59 |
| 16 | 266 | 383 | 432 | 267 |
| 33 | 510 | 389 | 439 | 394 |
| 64 | 989 | 399 | 446 | 402 |
| 65 | 1,013 | 685 | 731 | 687 |
| 96 | 1,405 | 688 | 776 | 693 |
| 192 | 2,834 | 988 | 1,042 | 998 |

[All cases and error measurements](operators.json) include one timing per shape. Head counts 1, 2, 4, 8 and 96 vary the number of independent heads. These are not fixed-work packing comparisons. Dory runs three GDP steps per model token. Mode 5 selects padded HMX at 33 or more steps for a single 96-head sequence with one final state and a supported VTCM layout. It uses HVX for decode. This opt-in crossover is a starting point from the sampled lengths.

Each mode ran 59 cases, including carried state through 683 steps per head count, random initial state, direct FP32 inputs and staged FP16 inputs. Padded and reduced-tile modes produced the same reported maximum errors in every case. Peak absolute state error reached 0.00120448 on HMX and 0.0000004712 on HVX against a double reference. HMX output error peaked at 0.0001587. These exceed the original HVX tolerance of 0.0001. The separate HMX screening threshold of 0.01 detects gross errors. It is not an accuracy guarantee. HMX remains experimental.

## What runs once and what runs every token

The [table generator](../../scripts/cache-conditioning.py) reads the same quantized Select checkpoint used for inference. For each budget it computes the progress and budget features, learned projections, entry scale and shift, input mixing, exit gate, per-layer scale, shift, gate, low-rank adapter gate and softplus of state alpha. The table uses FP32 and occupies 1,501,184 to 4,376,576 bytes per worker. The launcher checks model and table SHA-256 digests and the depth. This path is limited to an unmodified single-model worker with a fixed budget. It does not support adapters or speculative draft models.

The [learned graph](../../kernels/learned.patch) retains the table across requests but refreshes the backend input at execution. The data-dependent state update, RMS denominator, attention, adapter projections and recurrent state still run on each token. CPU evaluation of quantized projections can round differently from the original DSP graph. The [view experiment](../../kernels/views.patch) uses contiguous sections of the convolution buffer directly on single-token, single-sequence decode and broadcasts query heads and steps in one operation.

## Host and DSP timing

We profiled separately from the speed tests. [Host records and ranked DSP operations](profile.json) include the first 21 generated-token passes after prefill across three requests. There were 18 graph cache hits and three misses per configuration. The first decode after each prompt missed. The most recent graph is retained by the existing backend.

| Four-loop host measurement | Automatic HMX | With learned table |
|---|---:|---:|
| Graph nodes | 7,519 | 6,819 |
| Median graph preparation on miss | 51.55 ms | 37.21 ms |
| Median graph preparation on hit | <1 µs | <1 µs |
| Submitted queue buffer bytes per token | 1,038,312 | 778,848 |
| Asynchronous output read per token | 524,288 bytes | 524,288 bytes |
| Median time inside both queue writes | 4 µs | 4 µs |
| Median graph entry to final reply | 61.23 ms | 56.24 ms |

Queue buffers contain descriptors and reserved space. They do not measure activation traffic. The output read is 131,072 FP32 logits. The input table refresh uses synchronous writes outside the asynchronous counters. Queue calls measure host submission and completion through the FastRPC library. Reply waits include DSP execution. DSP queue residence, hardware issue utilization and physical memory traffic cannot be derived from those times.

The four-loop automatic path ran at 13.16, 13.18, 13.25 and 13.17 tokens/s for queue depths 1, 2, 4 and 8. We retained the original depth of eight. In a separate learned-table test, disabling packed weights reduced throughput from 14.52 to 4.48 tokens/s. Six HVX workers reached 13.94, blocking waits reached 14.19, and a reduced fusion mask reached 14.62. The instrumented host built at O1, O3 and O3 with link-time optimization reached 14.53, 14.54 and 14.61 respectively. These small differences do not justify changing compiler defaults. DSP compiler flags were held fixed.

### Four-loop decode profile

The combined preview spent a median 55.353 ms in DSP batches with an 87.75 µs gap between them. The learned table alone measured 55.690 ms and 94.91 µs. The combined trace shows HMX for prefill and HVX for the recurrent decode steps.

| Operation group | Median ms per token across all layers |
|---|---:|
| `ffn_up` | 10.802 |
| `attn_v+attn_k+attn_q+ssm_alpha` | 10.730 |
| `ffn_down` | 9.523 |
| `output` | 3.829 |
| `ssm_beta+attn_gate` | 3.374 |
| `ssm_out` | 3.185 |
| `GATED_DELTA_NET+CPY` | 2.638 |
| `loop_adapter_down` | 1.492 |
| `attn_q+attn_v+attn_k` | 1.388 |
| `loop_adapter_up` | 1.258 |

The three largest groups together account for about 31 ms per token. Medians are calculated separately. Counting matrix weights once per use, including repeated loops, gives 4.95 GB per token or 89.33 GB/s of logical throughput. Cache hits and packing can change physical traffic. Peak reported VTCM use was 8,368,128 bytes.

### Remaining experiments

1. Compare identical workloads with one, two and four heads packed per HMX invocation. Check carried-state drift on longer prompts before considering a default change.
2. Profile quantized unpacking and reductions inside the three largest projection groups. Test DSP compiler flags separately from the host builds.
3. Retain separate prompt and decode graphs across requests and measure first-token latency. Check additional attention, adapter and residual fusion against the control.
4. Measure queue residence, physical bandwidth and HMX/HVX utilization with device counters. Account for synchronous tensor writes and host sampling to complete the token timeline.
5. Test smaller rectangular scratch buffers, persistent state, DMA overlap and zero-copy transfers. Recheck thermal behavior and output quality for each candidate.

## Reproduction on this X2

On a checkout already set up for the [v0.4 experiments](../v04/hexagon.md), build with the same SDK, private PRIME library, gguf Python environment and Select file. The scripts keep separate host and DSP artifacts. The HMX build depends on the GLU build. Keep the paired host and DSP binaries together.

```bash
scripts/build-hmx.sh
scripts/build-meter.sh
scripts/test-hmx-rect.sh
OPENBLAS_NUM_THREADS=1 python scripts/cool-run.py timeout -k 2 30 taskset -c 0-3 .local/bench-env/bin/python scripts/cache-conditioning.py
for variant in learned views; do
    python scripts/cool-run.py timeout -k 2 35 taskset -c 0-3 python scripts/build-graph.py "--$variant"
done
./dory --x2-preview 4
```

Use `/quit` to close chat. The preview selects the views graph and automatic HMX prefill. CPU recovery uses the ordinary graph. Run `scripts/bench-hmx-rect.sh` for the matched four-depth operator selection comparison. Run it separately with each of `--meter`, `--learned`, `--views`, `--questions`, `--screen`, `--tune` and `--compiler` for the other comparisons. Each active measurement is time-limited and thermally guarded. Use `python scripts/report-hmx-rect.py` and `python scripts/profile-v05.py` to summarize complete measurements.
