"""Rank changes in BF16 reconstruction error using four-loop channel energy."""

import csv
import sys
from pathlib import Path
import gguf
import numpy as np


def load(file):
    return {t.name: t for t in gguf.GGUFReader(str(Path(".local") / file)).tensors}


ref, conventional, combined, im = map(
    load,
    [
        "dory-bf16.gguf",
        "study/conventional.gguf",
        "study/combined-v2.gguf",
        "study/im-4.gguf",
    ],
)
rows = []
for field, tensor in im.items():
    if not field.endswith(".in_sum2"):
        continue
    name = field.removesuffix(".in_sum2")
    energy = tensor.data.astype(np.float64).ravel()
    if not np.isfinite(energy).all() or np.any(energy < 0):
        raise ValueError(name)
    n = ref[name].data.shape[0]
    idx = np.linspace(0, n - 1, min(n, 8), dtype=int)

    def sample(model):
        t = model[name]
        if not np.array_equal(t.shape, ref[name].shape) or t.data.ndim != 2:
            raise ValueError(name)
        return gguf.dequantize(t.data[idx], t.tensor_type).astype(np.float64)

    original = sample(ref)
    if original.shape[1] != energy.size:
        raise ValueError(name)
    power = np.sum(energy * original**2)
    a, b = [
        float(np.sqrt(np.sum(energy * (sample(m) - original) ** 2) / power))
        for m in [conventional, combined]
    ]
    if not np.isfinite([a, b]).all():
        raise ValueError(name)
    rows.append((name, len(idx), a, b, b - a))
if len(rows) != 308:
    raise ValueError(len(rows))
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["tensor", "rows", "conventional", "combined", "difference"])
writer.writerows(sorted(rows, key=lambda r: -r[-1]))
