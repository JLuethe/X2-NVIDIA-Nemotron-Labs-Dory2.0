"""Suggest per-tensor promotions on a storage budget from measured input energy.
The ranking is a proxy, not an estimate of downstream task accuracy.
"""
import argparse
import csv
import json
from pathlib import Path
import gguf
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--bytes", type=int, default=3200000000)
args = p.parse_args()
root = Path(".local/v04")
matrix = {t.name:t for t in gguf.GGUFReader(root / "combined-select.gguf").tensors}
with Path("results/v04/inventory.csv").open() as f:
    inventory = {row["tensor"]:row for row in csv.DictReader(f)}
base = root / "balanced.gguf"
models = [base, root / "quality.gguf", root / "ultra.gguf"]
readers = [{t.name:t for t in gguf.GGUFReader(m).tensors}
           for m in [Path(".local/dory-bf16.gguf"), *models]]
remaining = args.bytes - base.stat().st_size
if remaining < 0:
    raise ValueError("budget must cover Balanced")
candidates = []
selected = {}
for name, row in inventory.items():
    if name + ".counts" not in matrix:
        continue
    energy = matrix[name + ".in_sum2"].data.astype(float).ravel()/matrix[name + ".counts"].data.item()
    tensors = [m[name] for m in readers]
    samples = np.linspace(0, tensors[0].data.shape[0]-1, min(8,tensors[0].data.shape[0]), dtype=int)
    def sample(t):
        return gguf.dequantize(t.data[samples], t.tensor_type).astype(np.float64)
    reference = sample(tensors[0])
    if reference.shape[-1] != len(energy):
        raise ValueError(name)
    losses = [float(np.sum(energy * (sample(t) - reference)**2)) * int(row["visits_k4"])
              for t in tensors[1:]]
    if not np.isfinite(losses).all():
        raise ValueError(name)
    selected[name] = 0
    for i in range(2):
        for j in range(i+1, 3):
            saved = losses[i] - losses[j]
            extra = tensors[j+1].n_bytes - tensors[i+1].n_bytes
            if extra > 0 and saved > 0:
                candidates.append((saved/extra, name, i, j, extra))
if len(selected) != 308:
    raise ValueError("unexpected importance coverage")
while True:
    before = remaining
    for _, name, i, j, cost in sorted(candidates, reverse=True):
        if selected[name] == i and cost <= remaining:
            selected[name] = j
            remaining -= cost
    if remaining == before:
        break
report = dict(budget=args.bytes, estimated_bytes=args.bytes-remaining,
              promotions={name:models[idx].stem for name, idx in selected.items() if idx})
print(len(report["promotions"]), report["estimated_bytes"])
(root / "plan.json").write_text(json.dumps(report,indent=2)+"\n")
