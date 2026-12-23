# Loop-aware calibration pilot

The [original corpus](corpus.txt) mixes prose, software, multilingual passages, dialogue, structured data and technical writing. The pilot takes the first three full 128-token chunks from identical text at each loop count. It is much smaller than the proposed full calibration split. It contains no evaluation fixtures.

The pinned collector tried to inspect a missing source on a non-matrix graph node. The [private collector build](../scripts/build-imatrix.sh) skips nodes without two sources before inspecting their names. It leaves the standard binaries unchanged.

For each dense matrix, divide the sum of squared inputs by its own observation count before averaging across loop counts with equal weights. Scaling the result back to the first run's count keeps the effective per-channel mean and chunk metadata consistent. This design uses the same distinct text for both builds. The combined method needs four passes, so calibration cost is higher. Check shared-block counts before accepting the result.

From the project root with the CPU build, BF16 file and uv installed, run the following steps sequentially. The analysis environment uses the pinned llama.cpp GGUF reader.

```bash
uv venv --python 3.12 .local/bench-env
uv pip install --python .local/bench-env/bin/python .local/llama.cpp/gguf-py
bash scripts/build-imatrix.sh
bash scripts/calibrate.sh
.local/bench-env/bin/python scripts/combine-imatrix.py
bash scripts/build-calibrated.sh
bash scripts/kl.sh
```

Local artifacts stay under `.local/study/`. The KL probe uses a separate development passage, one 32-token chunk and one loop. The saved logits include the exact input token IDs. The preliminary tensor screen samples up to 64 evenly spaced rows per tensor and measures relative reconstruction error. Model-level sensitivity still requires controlled perturbations. No new GGUF is approved for release by this recipe alone.

The combiner checks that collected tensors in physical blocks 14–37 have observation counts proportional to 1, 2, 3 and 4. Counts must remain constant elsewhere. It stops on missing visits, mismatched tensor sets or nonfinite statistics. Run `.local/bench-env/bin/python scripts/test-combine.py` to exercise the rule with small synthetic inputs. Passing that test alone does not validate the Dory matrices.
