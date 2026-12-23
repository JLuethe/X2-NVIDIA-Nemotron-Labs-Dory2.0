# Loop-aware calibration data

This research archive contains an importance matrix for llama-quantize. The matrix cannot run inference. NVIDIA provided the original [Dory 2.0 4B BF16 model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). Derived model materials follow OpenMDW-1.1. The project scripts use MIT terms. Both licenses are included.

The activation source was the v0.3 Q8 Head GGUF. We extended each v0.4 matrix by two 128-token chunks from the beginning of v6.txt. Each budget has 2,432 observations per fixed group and 2,432 times the loop count for shared groups. Before combining, divide channel sums of squares by the corresponding observation count.

- 43 groups with a median channel coefficient of variation above 0.20 use channelwise maxima across depths.
- 128 other recurrent groups weight the four budgets by 1, 1, 2 and 2 respectively.
- 137 remaining groups use the arithmetic mean.

The file records 19 chunks and 308 groups. The quantizer reports 159 additional quantizable tensors without statistics. Both experimental variants store all 159 in Q8_0. The matrix does not measure their sensitivity. Training data, new model weights and the BF16 source are excluded.

For reproduction on the prepared [project checkout](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0), use scripts/calibrate-v04.sh then scripts/calibrate-v06.sh. Alternatively, extract combined-select.gguf to .local/v06/ and verify its SHA-256 below. Run scripts/quantize-v06.sh to build the two experimental variants from the original BF16 GGUF. The scripts use project-relative paths and previously built tools. See [test results](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0/tree/main/results/v06).

`45a59145fdca4ce833733efaae6ea369cdc6375723918db594b693880cf93423`
