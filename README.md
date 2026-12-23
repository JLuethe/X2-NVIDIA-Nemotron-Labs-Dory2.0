# Nemotron Labs Dory 2.0 4B on Snapdragon X2

[![Dory loops through 24 shared layers up to four times. The Snapdragon X2 build shrinks from 8.24 GB to 2.52 GB. Next up is a Hexagon kernel for the 64 × 32 recurrent state.](social/dory-snapdragon-x2.png)](social/dory-snapdragon-x2.png)

Can a smaller GGUF preserve Dory's reasoning gains as the same block of layers runs one to four times? This independent project will test that question on an ASUS Zenbook A16 with Snapdragon X2 Elite Extreme and 48 GB of shared memory running ARM64 Linux.

[GGUF release page](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF) · [NVIDIA base model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)

## Snapdragon X2 preview
[Measured speed and BF16 comparison](RESULTS.md) · [Public download](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF)

[Run the 2.52 GB experimental build on Hexagon or Oryon](HEXAGON.md) · [Reproduce the BF16 reference](RUN.md)

The CPU and Hexagon-assisted runs gave identical answers on 48 short checks, 12 prompts at each loop count. Both scored 47/48. These checks validate basic operation. Broader accuracy and speed tests remain in progress.
[Follow the build and evaluation plan](PLAN.md) for the pinned BF16 checkpoint, test matrix and release criteria.

## Chat on the Zenbook

After [setup](HEXAGON.md), open a terminal in this folder and run `./chat`. The default is Hexagon with two loops and the fast v81 build. Use `./chat 4` for four loops or `./chat --cpu` for Oryon. Type `/new` to reset the conversation or `/quit` to shut down the local server. The launcher uses a temporary loopback port and a random API key. No cloud account is needed for inference.

Try asking “What is 7 plus 5?” followed by “Double that number.” For a harder comparison, repeat the same coding question in `./chat 1` and `./chat 4`. The preview uses a 4,096-token context and caps each reply at 512 tokens with thinking disabled.

## First experiment

1. Record BF16 answers and timings on the Oryon CPU at each loop count.
2. Compare a uniform 4-bit build with one that keeps selected recurrent tensors at higher precision. Match file sizes as closely as possible.
3. Score both builds on the same held-out prompts. Report task accuracy, agreement with BF16, time to first token, total response time and peak memory by loop count.

## License

Our original code and documentation use the [MIT License](LICENSE). NVIDIA's model weights and quantizations of those weights remain subject to the [upstream model terms](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16#license).
