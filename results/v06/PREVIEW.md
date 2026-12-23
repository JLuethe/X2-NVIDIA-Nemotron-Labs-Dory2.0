# Dory X2 Linux ARM64 preview

This archive runs the [v0.5 runtime experiments](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0/tree/main/results/v05) with v0.2 Select Q5/Q6. It includes the tested HVX and automatic HMX paths. The newer matrix-vector experiments remain separate.

Use a compatible Snapdragon X2 Linux system with Hexagon v81 firmware, the FastRPC driver, access to /dev/fastrpc-cdsp and /dev/dri/renderD128, Python 3.11+, curl, glibc and libgomp. The development system has 48 GB RAM. The archive is for a new directory. Keep the host plugin and DSP library together.

1. Verify the archive checksum and extract it with `tar -xzf dory-x2-linux-arm64.tar.gz`.
2. Enter `cd dory-x2` and run `./scripts/setup-preview.sh`. This verifies the packaged files and downloads 2.65 GB from Hugging Face. To use an existing copy, set `DORY_SOURCE_GGUF` to its absolute path.
3. Run `./dory --x2-preview 4` for chat. Replace 4 with 1, 2 or 3 for a smaller loop budget. Use `/quit` to exit. For CPU only, run `./dory --mixed 4 --cpu`.

The worker can retry on CPU if Hexagon startup fails. HMX prefill exceeded the original numerical tolerance in operator tests. Short smoke tests cannot establish sustained performance or long-context accuracy.

NVIDIA supplied the original [Dory 2.0 BF16 model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). The derived weights and conditioning data follow OpenMDW-1.1. Thanks to NVIDIA, ggml and llama.cpp contributors, Qualcomm FastRPC and Hexagon contributors, and the Linux Snapdragon community. Original project code is MIT licensed. See LICENSE, kernels/llama.cpp-LICENSE and notices for third-party terms.
