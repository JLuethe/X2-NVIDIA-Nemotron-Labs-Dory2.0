"""Weight-domain screening only. This does not measure end-to-end task loss."""

import csv
import sys
from pathlib import Path

import gguf
import numpy as np

base = Path(".local")


def load(name):
    reader = gguf.GGUFReader(str(base / name))
    return {t.name: t for t in reader.tensors}


original = load("dory-bf16.gguf")
preview = load("dory-x2-loop-q8.gguf")
pure = load("study/pure.gguf")
if not original.keys() == preview.keys() == pure.keys() or len(original) != 774:
    raise ValueError("tensor mismatch")


def sample(tensor, idx):
    rows = tensor.data.reshape(-1, tensor.data.shape[-1])[idx]
    return gguf.dequantize(rows, tensor.tensor_type).astype(np.float64)


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "tensor",
        "sample_rows",
        "preview_type",
        "pure_type",
        "preview_relative_error",
        "pure_relative_error",
    ]
)
for name, t in sorted(original.items()):
    if not np.array_equal(t.shape, preview[name].shape) or not np.array_equal(
        t.shape, pure[name].shape
    ):
        raise ValueError(name)
    n = t.data.size // t.data.shape[-1]
    idx = np.linspace(0, n - 1, min(n, 64), dtype=int)
    ref = sample(t, idx)

    def relative(test, ref=ref, idx=idx):
        x = sample(test, idx)
        error = np.sum((x - ref) ** 2)
        power = np.sum(ref**2)
        if not np.isfinite(error) or (not power and error):
            raise ValueError(test.name)
        return float(np.sqrt(error / power)) if power else 0

    writer.writerow(
        [
            name,
            len(idx),
            preview[name].tensor_type.name,
            pure[name].tensor_type.name,
            relative(preview[name]),
            relative(pure[name]),
        ]
    )
