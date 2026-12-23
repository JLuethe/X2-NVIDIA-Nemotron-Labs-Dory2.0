# Run the BF16 reference on Linux ARM64

Use a native compiler with C++17 support, CMake, Bash, curl, Git, GNU coreutils and Python 3.11 or later. The trace uses the Linux dynamic linker and shared GGML libraries. The build targets the local CPU. No GPU or NPU driver is required.

## Model sources

| NVIDIA release | Role in this project |
|---|---|
| [BF16 Safetensors](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) | Upstream architecture, tokenizer and independent reference for later checks |
| [GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) | Official BF16 export used for CPU inference and future quantization |
| [NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) | Separate mixed-precision release. No conversion from this checkpoint is needed. |

## Reproduce the smoke test

From the repository root, run the following commands. The download uses the GGUF revision and SHA-256 recorded in [the plan](PLAN.md). Rerunning the test replaces the local result JSON files.

```bash
bash scripts/build.sh
bash scripts/download.sh
python3 scripts/smoke.py
```

The build also produces llama-quantize, llama-imatrix and llama-perplexity. Set `JOBS` to change compile parallelism or `THREADS` to change inference threads. Both default to 12. The script runs a local server on a temporary loopback port for each loop count and shuts it down after that group. The weights, build and raw logs stay in `.local/`.

## What the test measures

- Compare token IDs for each raw prompt with [the stored fixtures](scripts/tokens.json) and decode them back to text. To regenerate those fixtures, run `python3 scripts/token_fixture.py` with Hugging Face tokenizers installed. This optional step downloads the pinned tokenizer.
- Use greedy decoding with thinking disabled, one slot, 4,096 context tokens, a 32-token generation limit and prompt caching disabled. Check exact answers after trimming whitespace, or parse and compare JSON. Repeat the first question after the other eleven as a basic check for carryover.
- Load [a small trace library](scripts/trace.c) only into the test server. It scans completed CPU graphs for consecutive layer outputs and checks the final vocabulary scores for nonfinite values. Instrumentation adds overhead. Use a clean server for throughput comparisons.
- Keep the attention cache (KV) and recurrent state (RS) buffer sizes separate. Each extra pass through the 24 shared layers keeps its own GDP and convolution state. Changing the attention cache policy only affects the KV component.
- Inspect the manifest and each loop's JSON in `results/bf16/`. The repeat is separate from the 48 scored responses. Timings include local HTTP overhead in `seconds`. Server timings are also recorded where available.

This test does not establish parity with a separate BF16 engine or evaluate extended reasoning. The simple prompts are public and excluded from the held-out evaluation.

## Preview quantization layouts

After verifying the BF16 file, run `bash scripts/estimate.sh`. The quantizer inspects all 774 tensors without writing weights. These are tensor storage estimates from the pinned runtime. File metadata and runtime memory are separate.

| Layout | Estimated MiB | Bits per weight |
|---|---:|---:|
| Q4_0 | 2,312.53 | 4.7128 |
| Q4_K_M | 2,561.58 | 5.2204 |
| Q4_0 with Q8_0 loop controls | 2,391.06 | 4.8729 |

The third layout changes 235 loop-conditioning, adapter and state-update weight matrices to Q8_0 for an estimated 78.53 MiB above Q4_0. It leaves the main shared projections on the baseline preset. This isolates a question raised by Dory's [architecture](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). How much accuracy can we recover by preserving the signals that change between passes through the same weights? A matched-size comparison is still needed.
