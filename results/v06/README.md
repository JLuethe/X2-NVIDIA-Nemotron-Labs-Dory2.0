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
