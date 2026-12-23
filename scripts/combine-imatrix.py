"""Equal loop-budget weighting of dense, per-input-channel imatrices."""

import hashlib
import json
import re
import shutil
from pathlib import Path

import gguf
import numpy as np

root = Path(".local/study")
paths = [root / f"im-{k}.gguf" for k in range(1, 5)]


def tensors(path, mode="r"):
    reader = gguf.GGUFReader(str(path), mode)
    return {t.name: t.data for t in reader.tensors}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


sources = [tensors(path) for path in paths]
if not sources[0] or any(s.keys() != sources[0].keys() for s in sources):
    raise ValueError("Mismatched tensor sets")
out = root / "combined.tmp.gguf"
shutil.copyfile(paths[0], out)
target = tensors(out, "r+")
counts = {}
shared = set()
fixed = set()
for key in target:
    if not key.endswith(".counts"):
        continue
    name = key.removesuffix(".counts")
    field = name + ".in_sum2"
    if any(s[key].size != 1 or s[field].shape != target[field].shape for s in sources):
        raise ValueError(name)
    rows = np.array([s[key].item() for s in sources], dtype=np.float64)
    if np.any(rows <= 0) or not np.isfinite(rows).all():
        raise ValueError(name)
    match = re.match(r"blk\.(\d+)\.", name)
    recurrent = bool(match and 14 <= int(match[1]) < 38)
    expected = rows[0] * (np.arange(1, 5) if recurrent else np.ones(4))
    if not np.array_equal(rows, expected):
        raise ValueError(f"unexpected loop counts for {name}: {rows}")
    (shared if recurrent else fixed).add(name)
    counts[name] = rows.tolist()
    means = np.stack([s[field].astype(np.float64) / n for s, n in zip(sources, rows)])
    if not np.isfinite(means).all() or np.any(means < 0):
        raise ValueError(name)
    # Retain the single-pass effective sample count and chunk metadata.
    target[field][:] = means.mean(axis=0) * rows[0]
    if not np.allclose(
        target[field] / rows[0], means.mean(axis=0), rtol=1e-6, atol=1e-12
    ):
        raise ValueError("normalization mismatch")
if not shared or not fixed or len(counts) * 2 != len(target):
    raise ValueError("unhandled statistics")
for data in target.values():
    if hasattr(data, "flush"):
        data.flush()
out = out.replace(root / "combined.gguf")
report = {
    "source_sha256": [sha(p) for p in paths],
    "combined_sha256": sha(out),
    "counts": counts,
    "shared": len(shared),
    "fixed": len(fixed),
}
(root / "imatrix.json").write_text(json.dumps(report, indent=2) + "\n")
