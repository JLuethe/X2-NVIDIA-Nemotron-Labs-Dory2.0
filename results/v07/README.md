# Snapdragon X2 experiments after v0.6

**Keep the existing preview and Select Q5/Q6 weights.** The most promising change was reusing three graphs on a warm server. Four-head packing worked inside Dory. The short runs provide little evidence of faster generation. After rebooting and restoring device permissions, the full model loaded again and the interrupted tests completed.

## What changed on the X2

The control is the v0.5 views graph, Select Q5/Q6, per-loop cache, HMX selector 5, microbatch 64, four host threads on cores 0–3, operation capacity 2048 and queue depth 8. Each cell is the mean generated tokens/s of two runs after one warmup with 32 input and eight output tokens. All completed runs produced the same eight token IDs as the control at the same depth, including warmups. This checks just one prompt. Small differences can be run noise.

| Experiment | 1 loop | 2 loops | 3 loops | 4 loops |
|---|---:|---:|---:|---:|
| Control | 29.64 | 22.66 | 18.05 | 14.67 |
| Four heads | 29.50 | 22.79 | 17.97 | 14.72 |
| Specialized projections | 29.43 | 22.44 | 17.81 | 14.60 |
| Resident table | 29.39 | 22.61 | 17.91 | 14.63 |
| Two graphs | 29.72 | 22.91 | 18.07 | 14.84 |
| Three graphs | 29.57 | 22.79 | 18.46 | 14.72 |
| Folded normalization and adapter gate | 29.90 | 23.24 | 18.43 | 14.69 |

[Raw prompt and generation rates](speed.json) · [DSP profiles](profile.json) · [Streaming responses](stream.json)

### Reusing work across requests

The model now owns one immutable conditioning table on HTP0 in the experimental static graph. The four-loop log shows one 4,376,576-byte upload. The dual graph keeps separate schedulers for prefill and generation. The prompt splits into 28 prefix tokens and four final tokens, so the two shapes continuously displaced each other. A third scheduler for the output-producing tail fixed that. Across three requests, prefill reuse went from 0/6 to 4/6. Both versions reused 20/21 decode graphs. Extra schedulers cost memory and the code targets one sequence.

At four loops, prompt processing rose from 76.92 to 78.96 tokens/s with three graphs. A separate streaming test measured time from sending the request until the first nonempty text delta. After warmup, median latency for three short arithmetic questions fell from 598.70 to 590.52 ms. The mean for two follow-ups fell from 833.18 to 822.51 ms. All six answers including warmup matched in each worker. The client sent the full conversation on each request with prompt caching disabled. This excludes server startup. After reboot the static, dual and folded variants measured 594.14, 589.91 and 582.96 ms respectively on the same three questions. All 30 responses across five variants matched their targets. Measurements from different boots may reflect different device conditions.

Folding the RMS weight into the conditioning scale and applying the adapter gate inside the down projection reduced four-loop decode from two DSP batches to one on each of 21 profiled tokens. It still needed a separate adapter up projection. The single-batch graph did not show a clear four-loop generation gain. The two- and three-loop folded samples were collected after reboot. The experimental scheduler reported compute buffer size warnings on teardown, so allocator accounting still needs checking.

### Matrix-vector kernels

One experimental build changed the Q5_0 sign-plane loop, split Q6_K integer accumulations, specialized the Q8_0 vocabulary head, wrote eligible MLP results directly in FP16 and specialized dispatch for recurrent projections. The per-format measurements use different tensors in that same build. These changes were tested together, so individual effects remain uncertain.

| Four-loop DSP median, µs | Control | Experimental |
|---|---:|---:|
| Q5_0 block 30 ssm_out, per call | 64 | 65 |
| Q6_K block 18 ssm_out, per call | 62 | 61 |
| MLP down, per token | 9,416 | 9,546 |
| Grouped recurrent V/K/Q and alpha, per token | 10,634 | 11,108 |
| Vocabulary output, per token | 3,770 | 3,793 |

There were 84 measurements per selected tensor and 21 decode passes for the per-token sums. The control read an estimated 90.04 GB/s of logical matrix payload based on tensor sizes and DSP batch time. **Physical DRAM traffic remains unmeasured.** The available PMUs exposed no DDR byte counter, devfreq exposed clock rates, and tracefs was inaccessible. Cache hits, packing and DMA can all change the physical byte count.

### HMX recurrence and precision

The [four-head patch](../../kernels/pack4.patch) groups adjacent heads for both state-key and state-query products in the running HMX path. It computes independent diagonal tiles and handles leftover heads individually. All 177 error reports across selectors 3, 4 and 5 matched the original reports byte for byte. Peak absolute output and state errors were 0.000159 and 0.001204. This preserves the original HMX accuracy limitation.

The [pipeline experiment](../../kernels/pipeline.patch) schedules the state-key product alongside HVX preparation, caps single-row matrix prefetch at two buffers and allows padded HMX for three recurrent steps under selector 3. All three selectors completed 59 operator cases each. For one 96-head, three-step decode case, padded HMX took 385 µs on the rerun (377 µs originally) versus 62 µs for HVX. Maximum state error rose from 3.36e-8 to 2.15e-4. The paths use different intermediate precision. Keep HVX for decode. In the post-reboot four-loop benchmark, the pipeline with HVX decode averaged 14.68 tokens/s. Switching to HMX decode dropped that to 11.70 tokens/s. The separate FP32 decay build averaged 14.68 tokens/s. All three matched the eight control token IDs. The pipeline changes showed no clear gain over the earlier 14.67 control. The effect of DMA alone remains unmeasured.

[Three-step measurements](three-steps.json) · [Maximum errors](errors.json)

### FastRPC interruption

The two-loop folded run failed mapping a 2 MiB buffer with error 0x1a. The pipeline selector 5 checker timed out opening a session. A fresh control checker traced two successful allocation calls followed by FASTRPC_IOCTL_INIT_CREATE returning errno 28 (ENOSPC) before loading weights. The CDSP reported running with no visible owner after cleanup and 27 driver references. The trace does not establish the cause. There is no evidence yet that the folded graph triggered the persistent failure.

After reboot and restoring device access, the one-loop smoke test placed 53/53 layers on HTP0, returned 42 for 17 + 25 and released its session. Driver references were zero before and after that test. This confirms recovery on this boot. The underlying failure could recur.

### Decay precision

The first FP32 decay build failed at eight steps with an output error of 0.0246. Explicitly zeroing the first strictly lower-triangular row and setting its diagonal to one fixed the failure. The revised kernel keeps prefix sums, differences and exponentials in FP32 before storing the FP16 decay tile. It passed the existing 0.01 HMX screening threshold on 59 cases per selector, 177 checks total. Peak absolute output error fell from 0.00015869 to 0.00006468 (59%). Peak state error fell from 0.00120448 to 0.00043650 (64%), still above the 0.0001 HVX tolerance. This improvement concerns the operator tests and does not establish better model answers.

## Model quality

The [CPU questions](../../scripts/compare-v07.py) add four reasoning and four code-reading or repair cases per depth. Each uses greedy decoding, a 12-token limit, thinking disabled, and exact comparison on stripped answers with a normal stop. Generated code is never executed. The original BF16 GGUF used an isolated ARM NEON dot product that widens BF16 exactly and sums FP32 products in double precision. Summation order differs from scalar code. The thermal guard interrupted the four-loop Select run at 78.3°C. Completed answers were retained and the remaining work was split into smaller batches.

| CPU model | 1 loop | 2 loops | 3 loops | 4 loops | Total |
|---|---:|---:|---:|---:|---:|
| BF16 | 3/8 | 4/8 | 4/8 | 4/8 | 15/32 |
| Select Q5/Q6 | 3/8 | 4/8 | 5/8 | 4/8 | 16/32 |

The two files produced identical [answer strings](answers.json) on 27/32 checks, including all eight four-loop questions. The one extra correct answer was the C++ increment question at three loops. Eight questions repeated at four depths cannot establish a quality advantage. Both models missed the tile, stock and Python sum questions at every depth.

The [precision comparison](precision.json) samples 16 evenly spaced output rows of 88 shared-block matrices whose types changed between Select and the existing higher-precision recurrent candidate. Each pair in relative_mse reports Select then candidate, ordered from one to four loops. The numerator sums squared weight errors against BF16 weighted by per-channel input energy from the v0.6 Select importance matrices. The denominator uses the same weighting on squared reference weights. This approximation ignores cross-channel correlations and downstream propagation.

All 88 sampled matrices showed lower average weighted error in the larger version. Block 18 ssm_alpha delivered the largest reduction per additional MB. Block 37 ssm_out showed the largest increase in benefit from one to four loops, with Select relative error rising from 0.00418 to 0.00537 versus 0.000221 to 0.000257 for Q6_K. These are candidates for a targeted quantization test. The proxy alone cannot justify publishing another model.

## Reproduction

Use the [X2 build prerequisites](../v05/#reproduction-on-this-x2), the same llama.cpp unity build, Select model, HMX build and operator reference CSVs. The precision script also uses [v0.6 calibration files and the recurrent model](../v06/). These commands are separate experiments on a prepared checkout. Run them sequentially. The benchmarks require working CDSP access.

```bash
scripts/build-pack4.sh
scripts/test-pack4.sh
scripts/build-direct.sh
scripts/build-pipeline.sh
scripts/build-decay.sh
python scripts/cool-run.py timeout 35 python scripts/build-graph.py --static
python scripts/cool-run.py timeout 35 python scripts/build-dual.py
python scripts/cool-run.py timeout 35 python scripts/build-dual.py --phases
OPENBLAS_NUM_THREADS=1 python scripts/cool-run.py timeout 35 .local/bench-env/bin/python scripts/cache-conditioning.py --fold
python scripts/cool-run.py timeout 35 python scripts/build-graph.py --fold
scripts/bench-v07.sh control
# Repeat individually with pack4, direct, static, dual, phases or fold.
source scripts/v07-common.sh
DORY_GRAPH=views python scripts/cool-run.py timeout -k 2 32 taskset -c 0-3 python scripts/ttft-v07.py
# Repeat with DORY_GRAPH=phases.
python scripts/cool-run.py timeout 35 python scripts/build-bf16-neon.py
scripts/compare-v07.sh
OPENBLAS_NUM_THREADS=1 python scripts/cool-run.py timeout 34 taskset -c 0-3 .local/bench-env/bin/python scripts/sensitivity-v07.py
python scripts/report-v07.py --partial
```

After a reboot, `scripts/resume-v07.sh PREVIOUS_BOOT_EPOCH` checks access, rejects the same boot, verifies real offload and cleanup, then runs the pending checks. Use the boot_epoch recorded by `python scripts/snapdragon.py` before reboot. The strict report requires all experiments. The partial report skips absent runs.
