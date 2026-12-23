# Rebuild one Dory experiment

The [manifest](manifest.json) records 14 historical quantizations, including the v0.4 Balanced, Quality and Ultra variants. It lists the original output sizes, SHA-256 digests and quantizer options. The later v0.6 Quality experiment uses different calibration inputs.

For normal use, download the [published Select Q5/Q6 model](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/tree/main). Rebuilding is useful for reproducing older comparisons.

## On a prepared X2 checkout

Use the original [NVIDIA BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) at `.local/dory-bf16.gguf`. The original quantizer came from llama.cpp revision `c7a2009584dce855eb7dece379010e89f1ceb521` and runs from `.local/build/bin/llama-quantize`. Use Python 3.11 or later.

The [importance matrix archive](https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/calibration/dory-x2-legacy-imatrices.zip) is needed only for calibrated models when their original local matrices are absent. It contains three small GGUF files with activation statistics.

```bash
curl -fL https://huggingface.co/Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF/resolve/main/calibration/dory-x2-legacy-imatrices.zip -o .local/dory-x2-legacy-imatrices.zip
python scripts/rebuild-experiment.py --help
python scripts/cool-run.py python scripts/rebuild-experiment.py balanced
```

The script verifies the BF16 and matrix checksums, builds one file in temporary storage and checks its SHA-256 before installing it at the original path. It never overwrites an existing model. Use `--check` to inspect the inputs or `--test` to rebuild and compare without installing. Different compilers, libraries or platforms can change the digest. A mismatch stops installation.

The Balanced test rebuild on the original X2 produced the same SHA-256 as the recorded 2,835,993,504-byte file. The other 13 entries contain the original measured digests.

## Additional benchmark record

The [two-loop recheck](two-loop-recheck.json) and [earlier run](../x2/htp-k2-2.json) used the same Loop Q8 model and different DSP binaries. Both answered the two short arithmetic questions correctly. These runs are smoke tests and should be kept separate from throughput comparisons.
