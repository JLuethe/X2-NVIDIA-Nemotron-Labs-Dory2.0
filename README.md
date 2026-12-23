# NVIDIA Nemotron Dory 2.0 4B on Snapdragon X2

[![Dory loops through 24 shared layers up to four times. The Snapdragon X2 build shrinks from 8.24 GB to 2.52 GB. The original roadmap shows the 64 × 32 recurrent state.](social/dory-snapdragon-x2.png)](social/dory-snapdragon-x2.png)

**[Download the Linux ARM64 runtime](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0/releases/tag/v0.6-preview)** · [Installation and calibration](results/v06/)

**[FastRPC recovery and graph memory checks](results/v08/)** · Source checkout only. The guarded host is opt-in with `./dory --x2-guard 4`.

[Rebuild historical GGUF experiments](results/rebuild/) · Recipes and checksums for 14 variants, with calibration inputs on Hugging Face.

**[Latest X2 experiments](results/v07/)** · Reusing prompt and decode graphs reduced warm time to first text from 599 to 591 ms in a short four-loop test. The preview and weights remain unchanged.

On a compatible Snapdragon X2 Linux machine with CDSP access, run `scripts/install-preview.sh` from this checkout, then `~/.local/opt/dory-x2-preview/dory --x2-preview 4`. The installer checks the archive and downloads the matching 2.65 GB model. The opt-in package contains the v0.5 runtime.

**[X2 runtime measurements](results/v05/)** · Four-loop generation rose from 13.19 to 14.80 tokens/s (+12.2%) with the same [v0.2 Select Q5/Q6](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/Dory2.0-4B-X2-Select-Q5-Q6-v0.2.gguf) weights. The short test used 32 prompt tokens and eight generated tokens. HMX accelerates longer prompt processing and HVX handles recurrent decode.

After the [preview build](results/v05/#reproduction-on-this-x2), run `./dory --x2-preview 4`. HMX exceeded the original numerical tolerance in state tests, so the preview stays opt-in.

[Previous X2 decode results](results/v04/hexagon.md) · Four-loop generation reached 13.21 tokens/s on a short v0.2 Select test. The default runtime is unchanged.

**[v0.3 CPU preview](results/v03/)** · [2.65 GB Q8 Head and 2.45 GB Compact](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF) · [CPU checks](results/v03/quality.json)

On Linux ARM64, run `./install.sh --cpu --head` followed by `./dory --head 2 --cpu`. For Compact, replace `--head` with `--compact` in both commands. The new files use loop-aware calibration. [Post-reboot X2 checks](results/v04/) passed ten full NPU reloads with v0.2 Select and an experimental FastRPC allocator. Both v0.3 files passed a one-loop Hexagon smoke test with this allocator. The CPU preview package is unchanged.

**[v0.2 Select](results/v02/)** · [2.65 GB GGUF](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/Dory2.0-4B-X2-Select-v0.2.gguf) · [Measured performance](results/v02/benchmarks.json)

After [Linux X2 and FastRPC setup](HEXAGON.md), run `./install.sh`, then `./dory 2` or `./dory auto`. Select uses higher precision for the output head and block 39’s key projection. It generated 28.38 tokens/s at one loop and 11.74 at four in a short 32+8 test. Both versions scored 10/12 on the matched one-loop check. The optional Q5/Q6 variant scored 11/12. Try it with `./install.sh --mixed` and `./dory --mixed 2`. Keep the smaller preview if memory matters.

**v0.1 experimental preview** · [Download the 2.52 GB GGUF](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/Dory2.0-4B-X2-Loop-Q8-v0.1.gguf) · [Hexagon setup](HEXAGON.md) · [Test results](RESULTS.md)

Dory can run the same 24 layers one to four times per token. You can change the loop count without changing model files. We tested this independent mixed-precision build on an ASUS Zenbook A16 with Snapdragon X2 Elite Extreme, 48 GB of shared memory and ARM64 Linux.

## Current status

[Recovery and prefill work](results/v03/) includes automatic CPU fallback in both chat modes. If FastRPC cannot create a DSP session, use `./install.sh --cpu --mixed` followed by `./dory --mixed 2 --cpu`. Benchmark commands still fail if the requested device cannot run.

The experimental [single-token decode kernel](results/decode/) pipelines the three recurrent steps per Dory token across 96 heads. The v0.2 runtime remains the default.

[Overnight CPU results](results/overnight/) cover 400 synthetic tasks at each loop count. Four loops solved 233/400. Two loops gave the lowest time per correct answer under a 160% CPU quota. The [Linux MSM memory workaround](HEXAGON.md#fastrpc-allocation-failures) restored full layer offload in [short tests](results/recovery/) at one and four loops.

The [2.52 GB mixed-precision GGUF](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF) is public. The [64 × 32 Hexagon kernel](kernels/) shown as “Next up” in the illustration now runs on the Zenbook. It is opt-in and uses the same weights.

| Check | Result |
|---|---|
| [Kernel arithmetic](results/rect/errors.csv) | All 34 cases passed. Maximum absolute state error was below 0.0000004. |
| [Phase 1 validation](results/phase1/) | 1,915 stress tests, eight FP16 rounding checks and two CPU fallback checks passed. |
| [One-hour stability](results/phase1/#one-hour-stability-test) | 9,573 requests at two loops. No failures or changes in repeated answers across four short prompts. |
| [New prompts](results/phase1/answers.json) | Both X2 builds scored 11/16, with different misses. BF16 scored 12/16. |
| [Compact prototype](results/compact/) | VTCM reservation fell 55.6%. All 24 new batching and state-copy cases passed at operator level. |
| [Hexagon execution](results/rect/trace-example.txt) | 408 rectangular update records in the two-loop probe including warm-up. |
| [Answer comparison](results/rect/summary.json) | All 48 answers matched the previous build. Both missed the same one-loop question. |
| [Speed comparison](kernels/README.md) | Median inference time fell from 872 to 752 ms at one loop and from 1,301 to 1,121 ms at two loops. |

The timing test used 128 input tokens and 16 generated tokens. The original 48 answers came from 12 prompts at four loop counts. The new set adds four prompts at the same loop counts. Longer conversations, sustained long-form generation speed and accuracy on unseen tasks are still open.

## Engineering plan

[Follow all 80 tasks across eight phases](ROADMAP.md). Phase 1 is complete. Next, investigate the differing Python answers at three and four loops. Use the [408 kernel timings](results/phase2/) to guide HVX and DMA profiling. The later phases cover mixed precision, loop-aware calibration, inference policies and a 400-task evaluation.

## Try it locally

For the Oryon CPU, start with the [Linux build requirements](RUN.md). You can skip the Qualcomm SDK. If you already have the repository, start from the build step in its root directory.

```bash
git clone https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0.git
cd X2-NVIDIA-Nemotron-Labs-Dory2.0
bash scripts/build.sh
bash scripts/download-x2.sh
./chat --cpu
```

For the Hexagon NPU, complete the [v81 and FastRPC setup](HEXAGON.md) with the fast build. Run `./chat` for two loops or `./chat 4` for four. Restart chat to change the loop count. Type `/new` to clear history and `/quit` to exit. Chat runs locally with a 4,096-token context, a 512-token reply limit and thinking disabled.

## What changed in the file?

We quantized [NVIDIA’s 8.24 GB BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) directly, without fine-tuning. The Q8 in the filename refers to 235 loop-control, adapter and state-update matrices. Another 232 matrices use Q4_0, the output head uses Q6_K and 306 tensors remain F32. The [tensor report](results/x2/layout.json) includes both file hashes. We still need to compare this layout with standard presets at similar file sizes.

## Original preview measurements

Hexagon processed prompts about twice as fast, while Oryon generated more tokens per second. These are medians of three warm runs with 128 input tokens and 16 generated tokens. The Hexagon configuration also uses the CPU.

| Loops | Backend | Prompt tokens/s | Generated tokens/s | Prompt + generation ms |
|---|---|---:|---:|---:|
| 1 | Oryon | 170.93 | 39.41 | 1,129 |
| 1 | Hexagon + host | 353.01 | 28.90 | 882 |
| 2 | Oryon | 115.03 | 28.00 | 1,644 |
| 2 | Hexagon + host | 241.72 | 19.99 | 1,280 |

The BF16 reference and both quantized runs produced identical answer text on all 48 checks. Each passed 47. All three returned `snapdragon` instead of `snap` for `print('snapdragon'[:4])` at one loop. These were 12 short prompts repeated at four loop counts with thinking disabled. [See the measurements and limitations](RESULTS.md) before drawing conclusions about longer tasks.

## Experimental 64 × 32 Hexagon kernel

Dory’s recurrent memory uses 64 key dimensions and 32 value dimensions per head. The default runtime sends this update to the CPU. The [new HVX kernel and tests](kernels/) run it directly on Hexagon v81 with the same GGUF. The table above describes the original runtime.

After the fast Hexagon setup, run `scripts/build-rect.sh` and `scripts/check-rect.sh` from the GitHub checkout. Start chat with `HTP_BUILD=rect ./chat 2`. The new path matched the original answer text on all 48 short checks. Longer prompts and sustained use still need testing.

## Credits

Thanks to NVIDIA’s Nemotron team and [Shantanu Acharya](https://github.com/ggml-org/llama.cpp/pull/32766) for Dory and its llama.cpp support, [Yanzhao Wang](https://github.com/ggml-org/llama.cpp/pull/22837) and [Max Krasnyansky](https://github.com/ggml-org/llama.cpp/pull/29199) for Hexagon kernels, and [Nicola Nicodemo](https://github.com/n1c0la84/book4-edge-linux) for the FastRPC work. [Abdelkareem Kobo’s HexEngine](https://github.com/abdelkareemkobo/hexengine) informed our experiments. Thanks also to the Qualcomm and llama.cpp communities.

## License

Our original code and documentation use the [MIT License](LICENSE). NVIDIA’s weights and this quantization use [OpenMDW 1.1](https://openmdw.ai/license/1-1/). See the [Hugging Face model card](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF) and [NVIDIA’s base model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16).

## Ongoing experiments

The [roadmap](ROADMAP.md) links each completed task to evidence. The [calibration pilot](calibration/) tests how often shared weights are observed at each loop count. The [four versus eight row experiment](results/phase2/#four-and-eight-rows-per-update) and [frozen evaluation](evaluation/) have separate correctness checks.

If the original allocator fails, use the opt-in `rect-dma` build or the partial offload option. Earlier on-device measurements remain specific to their recorded builds. The experimental [compact layout](results/compact/) has passed direct operator checks. Use the preview as the control until the candidate passes full-model testing.
