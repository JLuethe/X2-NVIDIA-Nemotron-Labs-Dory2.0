# v0.3 validation on Snapdragon X2

## CPU preview

After cloning the project on Linux ARM64, choose either variant. FastRPC is optional for CPU installation. The source build requires the [CPU prerequisites](../../RUN.md). The v0.2 Select model remains the default without a variant option.

```bash
./install.sh --cpu --head
./dory --head 2 --cpu
```

Use `--compact` in both commands for the smaller model. Use `auto` in place of `2` to switch loop counts during chat. The two downloads are available on [Hugging Face](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF). Both keep NVIDIA's model terms. Our original scripts and documentation are MIT licensed.

The public release packages source and patches. For a matching Linux X2 system, `bash scripts/package-runtime.sh` bundles the local CPU server, the previously tested eight-row Hexagon build and both chat modes in `.local/v03/runtime-linux-arm64.tar.gz`. This archive excludes weights, FastRPC and SDK headers. We tested the extracted bundle with the Q8 Head file already present, including CPU installation and adaptive chat. We have not tested a clean source build on another machine.

## CPU results

On the same 12 [development prompts](../../scripts/prompts.json), all three models scored 11/12 with one loop and 12/12 at each higher budget. The archived BF16 reference also missed the one-loop Python slice. There is no measured accuracy gain here. A broader reasoning comparison remains open.

Median request time in seconds, including prompt processing and generation, on cores 0–3 with four threads, per-loop KV and greedy decoding follows. Each prompt ran once per model and loop budget. The small differences are sensitive to run order and output length. [Individual answers, timings and model checksums](quality.json) are included.

| Model | File bytes | 1 loop | 2 loops | 3 loops | 4 loops |
|---|---:|---:|---:|---:|---:|
| v0.2 mixed | 2,654,008,032 | 0.946 | 1.410 | 1.876 | 2.338 |
| v0.3 Compact | 2,452,681,632 | 0.934 | 1.398 | 1.863 | 2.325 |
| v0.3 Q8 Head | 2,654,008,032 | 0.946 | 1.409 | 1.874 | 2.337 |

## Recovery

After reboot, [both v0.3 variants passed a one-loop Hexagon smoke test](../v04/#after-the-clean-boot) using an experimental RPC library. The following describes the original run.

On Linux 7.3.6-47-omarchy the CDSP remote processor reported running. No process was holding the FastRPC device before the checks. An ioctl trace of the raw checker recorded two successful buffer allocations followed by `FASTRPC_IOCTL_INIT_CREATE` (0xc0185205) returning errno 28, ENOSPC. The checker uses no GGUF. This failure occurs earlier than the [previous mapping failures](../decode/). Reducing the GGUF size alone cannot address this startup failure.

The standard eight-row runtime also failed the first strict load. Before and after that attempt, we saw 31 distinct DMA buffer inodes in readable same-user file descriptors, zero CDSP owners and 858 FastRPC module references. The module count measures driver references. IOMMU groups for CDSP expose reserved regions and the DMA-FQ domain type. They do not expose current free IOVA ranges here. The global DMA buffer table and kernel allocation traces were unavailable. A kernel-side leak, fragmentation and address-space exhaustion remain unconfirmed. We did not reset CDSP or restart the machine.

The actual failed Hexagon chat recovered on CPU and answered 17 + 25 correctly. Three independent CPU model loads with v0.2 Q5/Q6 answered 42 and exited cleanly. In interactive chat, a mapping failure triggers one attempt at partial placement. A session failure goes directly to CPU. Recovery closes all depth workers and replays completed history plus the pending question. Discard any partial reply printed before the retry notice. Benchmark tools stay strict.

```bash
python scripts/test-recovery.py
export DORY_MODEL=.local/v02/mixed/select.gguf DORY_UBATCH=64 GGML_HEXAGON_MBUF=128M,256M
python scripts/cool-run.py timeout -k 2 24 taskset -c 0-3 python scripts/check-reloads.py cpu
python scripts/cool-run.py timeout -k 2 24 taskset -c 0-3 python scripts/check-reloads.py rect
```

## Where generation time goes

The [one-loop measurements](../decode/) imply 35.17 ms per token for the control and 34.92 ms for dedicated decode. The microbenchmark saves 13 µs per recurrent operator. One loop visits 23 GDP layers, so 23 × 13 µs is about 0.30 ms per token, or 0.85% of the control time. This estimate explains the scale of the observed gain. Operator medians are a proxy for end-to-end costs.

The [earlier queue probe](../overnight/sync-times.csv) measured median idle synchronization of 0.104 µs, submission of 3.698 µs and completion wait of 618.21 µs for three steps after warm-up. Completion includes device work. This does not isolate application-level CPU–NPU synchronization. Matched two-, three- and four-loop decode measurements and fresh profiling are blocked at session creation.

### Batch gaps

We reanalyzed a four-loop v0.1 eight-row smoke trace with [batch-gaps.py](../../scripts/batch-gaps.py). For each single-token pass, we used the aggregate batch cycle rate to convert gaps between consecutive device batches to microseconds. The [four samples](batch-gaps.json) each contain 13 batches and 56 fused GDP calls. Median DSP batch time totaled 62.54 ms, including 4.12 ms of GDP and 2.35 ms for the Q6_K output projection. Median gaps totaled 5.01 ms. Those intervals include CPU work, transfers, profiling and scheduling. The trace cannot identify the fraction recoverable by synchronization changes. These numbers come from the older runtime and model.

## Experimental prefill

The [v81 patch](../../kernels/prefill.patch) compiled locally. It specializes FP16 Q/K/V, 96 heads, a single sequence, fused state copy and a 64 × 32 state. It processes prompt tiles of up to 16 GDP steps, preserving state across tile boundaries. It packs eight-lane results into a full HVX vector before scaling and storing. The same reduction is used in experimental decode. It reuses the double-buffered DMA layout. No speedup or accuracy claim is made for this build.

The pinned HMX path requires value width divisible by 64. Padding 32 to 64 doubles the state storage per head from 8 KiB to 16 KiB at FP32. The model selects every third GDP output, multiplies by a SiLU gate, then applies grouped RMS normalization and learned scaling before the dense projection. Direct projection fusion would have to preserve each step and coordinate multiple heads. Projection fusion and rectangular HMX remain open. The default stays on the previously tested eight-row runtime.

After CDSP recovery, run the strict load check first. Then use these short checks one at a time.

```bash
bash scripts/build-prefill.sh
bash scripts/check-prefill.sh
bash scripts/bench-decode.sh 1 2 3 4
```

The prefill checker compares 13 prompt and transition cases plus 35 decode cases against the control and checks trace tags 512–607. These checks have not run on CDSP yet.

For longer prompts, `bash scripts/bench-prefill.sh 1` requires the operator checks to pass first. It compares three measured 128-input, 16-output requests per build, checking that the inputs and generated token IDs match.

## Quantization

We collected activations with v0.2 Q5/Q6 as a proxy to fit short CPU runs. The expanded text combines [the original corpus](../../calibration/corpus.txt) and [the extension](../../calibration/extension.txt). Each depth consumed eleven 128-token chunks. We split depths three and four into batches of 4, 4 and 3 chunks after a thermal stop on an earlier attempt. That partial run was discarded.

The [matrix manifest](imatrix.json) records 151 fixed and 157 shared inputs. Each fixed entry has 1,408 observations per budget. Shared entries have 1,408, 2,816, 4,224 and 5,632 respectively. We averaged per-channel mean squares with equal weight for each budget. The collector's optional statistics were excluded. The quantizer reported 159 quantizable tensors without an importance entry.

Compact uses BF16 source weights, Q4_0 for the output head, Q8_0 for loop and state-update matrices and the block 39 attention key, Q6_K for block 18's recurrent output and Q5_0 for block 30's. The Q8 Head variant copies the v0.2 mixed output head. We verified the other 773 tensor payloads match Compact exactly. The file sizes differ by 201,326,400 bytes including metadata.

To reproduce, start from the v0.2 mixed setup and the [patched importance collector](../../scripts/build-imatrix.sh) in `.local/study`. Use the Python environment with gguf and NumPy.

```bash
scripts/calibrate-v03.sh
scripts/quantize-v03.sh
python scripts/cool-run.py taskset -c 0-3 .local/bench-env/bin/python scripts/head-v03.py
scripts/quality-v03.sh mixed compact head
python scripts/report-v03.py
```
