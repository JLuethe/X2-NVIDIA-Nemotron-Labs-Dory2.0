# Experimental Dory X2 runtime

These tests use the v0.2 Select GGUF, per-loop KV, four host threads, a 64-token microbatch, the private PRIME allocator and the v0.4 fused graph on a Snapdragon X2. The installed default and public GGUF files are unchanged.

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
