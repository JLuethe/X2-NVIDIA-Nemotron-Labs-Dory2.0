# Experimental quantization builds

[Build commands, SHA-256 hashes, sizes and tensor types](builds.json) cover nine local models. Each uses the original verified BF16 GGUF. No candidate has replaced the preview. Reproduce with `python scripts/variants.py`, then run `scripts/manifest.py` with the pinned llama.cpp gguf-py package installed.

Each file has 774 tensors. The 306 FP32 tensors stay FP32. The pure control has 468 Q4_0 matrices, the standard Q4_K_M build has 436 Q4_K and 32 Q6_K, and the Q8_0 reference has 468 Q8_0. The Q5_0 and Q6_K variants change 87 shared-block matrices each. The attention experiment raises 24 attention projections and the GDP experiment raises 69 SSM matrices. Head and embedding variants change one tensor each relative to the preview.
