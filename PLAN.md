# Dory 2.0 evaluation protocol

[Current status](README.md#current-status) · [Eight-phase task tracker](ROADMAP.md)

This document describes the evaluation method. The task tracker records implementation progress.

**Release goal** — Ship one tested GGUF and a local launcher for the 48 GB Zenbook A16 running ARM64 Linux. Let users choose one to four loops without downloading different weights. Recommend a default based on time to a correct answer. Prioritize Hexagon v81 acceleration and keep Oryon CPU as the reference and fallback.

**Research question** — At the same file size, does giving selected recurrent tensors more precision preserve more of BF16's four-loop accuracy gain than ordinary quantization? If the standard build wins, ship it and publish the comparison.

## Engineering preview

The [NPU-first preview](HEXAGON.md) exercises both backends with a single mixed Q4 and Q8 file. The 12 public prompts are development checks. They are excluded from the later quality evaluation. The [experimental 64 × 32 kernel](kernels/) now handles that update on Hexagon. Next compare multi-turn cache behavior, long inputs and sustained power against the original runtime. The remaining phases describe the full release.

## 1. Establish the reference

- [x] Record the OS, kernel, compiler, CPU topology, frequency policy, power source, memory and available disk in a run manifest. Keep downloaded weights and builds under `.local/`. Allow 35 GiB for the first round and check space before each build.
- [x] Build CPU-only `llama-server`, `llama-quantize`, `llama-imatrix` and `llama-perplexity` from [the fork NVIDIA documents](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521). Pin the commit and record any ARM64 patches. Track [upstream support](https://github.com/ggml-org/llama.cpp/pull/32766) separately.
- [x] Download [NVIDIA's BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9). Verify the 8,243,634,912-byte file against NVIDIA's SHA-256 below before loading it.

```text
9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17
```

- [x] Run 12 short, checkable prompts at each loop count. Use a fresh process per setting, 4,096 context, one slot, the supplied chat template, greedy decoding and no prompt reuse. Set `--override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop"` and substitute 1, 2, 3 or 4. Confirm the effective setting in logs and verify recurrent execution counts with a trace.
- [ ] Check tokenization, stop tokens, finite logits, repeatability and isolation between requests. Compare a small fixed token sequence against an independent BF16 implementation if available. Document any missing cross-check. Resolve crashes, ignored loop settings or corrupt output before tuning.

**First deliverable** — A reproducible build script, manifest, smoke test and 48 recorded BF16 responses. These validate the runtime. They do not establish a quality ranking.

## 2. Freeze the evaluation before tuning

| Split | Proposed workload | Use |
|---|---|---|
| Calibration | 128 excerpts, up to 512 tokens each | Estimate activation importance |
| Development | 80 tasks across seven categories | Select tensor types, threads and loop defaults |
| Held out | 400 tasks across seven categories | Compare the finalists once |

Cover mathematics, Python generation, code repair, structured outputs, document questions, instruction following and multi-turn dialogue. Use exact answers, isolated unit tests, evidence checks and field validation where applicable. Use public, redistributable examples or original fixtures. Split by source document and problem family, remove near duplicates and commit dataset hashes, scoring rules and seeds before tuning. Never execute generated code on the host.

Keep prompt IDs, template, reasoning setting, sampling and token limits identical across candidates. Reserve room for generation in the context window. Score missing, truncated and invalid answers as failures and report them separately. Pilot the limits on development data. Estimate the full runtime from the pilot before starting the held-out run.

## 3. Build the smallest useful comparison

[NVIDIA's configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be/config.json) has 14 input, 24 recurrent and 14 output layers. The model executes 52, 76, 100 or 124 layer visits at one through four loops. The layers have different costs, so measure latency directly.

| Build | Change | Decision it supports |
|---|---|---|
| BF16 | NVIDIA reference | How much does each loop help on our tasks? |
| Q4 control | Q4_0 on eligible tensors, log exceptions | What is the simplest working baseline? |
| Standard | Q4_K_M where supported | Does a common preset already solve the problem? |
| Adaptive | Promote sensitive recurrent projections to Q6_K or Q8_0 and offset bytes elsewhere | Does precision placement help? |
| Calibrated | Keep the adaptive layout fixed and vary calibration | Does sampling all loop counts improve fidelity? |

- [ ] Inspect GGUF names, shapes, row alignment and actual storage with [GGUF Precision Lab](https://github.com/JLuethe/gguf-precision-lab). Verify the layer mapping and preserve required types for norms, state and conditioning. Quantize each candidate directly from BF16.
- [ ] On development data, promote one tensor family at a time. Compare next-token KL divergence on identical prefixes at one and four loops before running full answers. Include a similarly sized promotion outside the recurrent block as a control.
- [ ] Match the adaptive build to a standard baseline within 2% in bytes. Record effective bits per weight and all tensor types. If matching fails, present a size versus quality trade-off.
- [ ] Verify that importance collection sees repeated uses of the same tensor. Compare one-loop calibration against an equal mix of loop counts using equal total input tokens. Normalize by observed contributions so repeated visits do not silently dominate. Skip this variant if the collector cannot be validated.

## 4. Pick the release build

Run BF16, the strongest standard control and one custom finalist on the same 400 held-out tasks at all four loop counts. That is 4,800 generations. Keep the held-out set closed until the candidates and default are frozen.

- Report task accuracy and agreement with BF16 separately. Compare the change in accuracy from one to four loops for each build. Show paired 95% bootstrap intervals over tasks and per-category regressions. Treat wide intervals as inconclusive.
- For speed, use 128, 512 and 2,048 input tokens with 128 generated tokens. Run one warm-up and ten timed trials per setting in alternating order. Report cold load separately, median and p95 time to first token, prompt and decode rates, peak RSS and temperatures.
- For real tasks, divide total elapsed generation time including failures by correct answers. Report output length and completion rate alongside that number. Report energy per correct answer only when reliable power readings are available.

**Proposed decision rules** — Aim for a file under 3.5 GB and no more than a two percentage point observed accuracy loss against BF16 at two and four loops. These are screening targets, not proof of equivalence. Prefer the simpler build in a tie. Recommend the fastest mode within two points of the best development accuracy. If none of the compact builds qualify, test Q8_0 on development data and disclose the size cost. A failed final evaluation requires fresh held-out data for another selection round.

## 5. Tune Snapdragon performance

1. **Oryon** — Sweep CPU thread counts and affinity for prompt processing and generation separately. Reuse the [Qwen benchmarking approach](https://github.com/JLuethe/S16-Qwen4-35B-A3B). Repeat the winning profile under sustained load for one hour.
2. **Cache** — Compare `per_loop` and `last_loop` at two and four loops. Check memory, answer quality and multi-turn history. Clear state on mode changes until cache compatibility is verified.
3. **Hexagon** — Use the [HexEngine lab](https://github.com/JLuethe/snapdragon-x2-hexengine-lab) to check operator coverage and compare projection outputs with CPU. Measure transfers and CPU fallbacks before proposing NPU prompt processing.
4. **Adreno** — Use the [OpenCL lab](https://github.com/JLuethe/snapdragon-x2-opencl-lab) to test short inputs and numerical agreement first. Supervise longer GPU runs given prior watchdog recoveries.

Keep accelerators experimental until they improve end-to-end time without a measured quality regression or instability. Defer automated routing and self-speculative decoding until the selected runtime supports them and the fixed modes are reliable.

## 6. Publish and verify

- [ ] Test a clean install, checksum verification, offline restart, all four modes and a missing-accelerator fallback. Bind any server to loopback by default.
- [ ] Publish build recipes, patches, evaluation scripts, redistributable results and known failures on GitHub. Adapt the [Decision comparison harness](https://github.com/JLuethe/snapdragon-x2-nemotron-decision/tree/main/v2) and [Cascade precision study](https://github.com/JLuethe/nemotron-cascade-3-snapdragon/tree/main/research/v2) to generative scoring.
- [ ] Upload the selected GGUF, checksum, exact runtime revision, usage examples and measured hardware requirements to [Hugging Face](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF). Include upstream terms and notices. MIT covers our original code and documentation.
- [ ] Download the public file into a clean directory, verify its hash, reproduce the smoke tests and tag the matching GitHub revision.
