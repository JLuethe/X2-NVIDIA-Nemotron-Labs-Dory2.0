# One-loop importance matrix

The [pilot](../../calibration/) processed three chunks of 128 tokens from the original calibration text. The CPU run used the BF16 GGUF, three threads and a 160% CPU quota. Each of the **308 entries** recorded 384 input rows. The pinned quantizer loaded all 308 entries in a dry run.

The [audit](one.json) records both hashes, every observation count and the names of 13 optional statistics arrays with nonfinite values. All required squared sums and counts were finite. To keep the comparison consistent, the exporter writes only squared sums and counts for both the conventional and combined files. It verifies their values after reopening the GGUF.

The quantizer reported [159 uncovered weights](uncovered.txt). These are 158 loop-conditioning weights and the state-update weight. The preview recipe keeps those at Q8_0. Do not infer importance values for missing tensors. The remaining loop counts must still demonstrate that repeated layers accumulate observations correctly.

After generating the one-loop file, reproduce the checks from the repository root.

```bash
.local/bench-env/bin/python scripts/combine-imatrix.py --baseline
.local/build/bin/llama-quantize --dry-run --imatrix .local/study/conventional-im.gguf \
    --tensor-type '(loop_|state_update).*[.]weight$=q8_0' \
    .local/dory-bf16.gguf .local/study/dry.gguf Q4_0 1
```
