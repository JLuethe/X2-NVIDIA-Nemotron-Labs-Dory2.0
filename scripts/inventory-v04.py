"""Rank precision candidates by sampled weight error and loop exposure."""
import csv
import json
import re
from pathlib import Path
import gguf

root = Path(".local/v04")
files = {key: root / (key + ".gguf") for key in ["balanced", "quality", "ultra"]}
files.update(head=Path(".local/v03/head.gguf"), q8=Path(".local/study/q8.gguf"))
with Path("results/overnight/sensitivity.csv").open() as f:
    rows = {r["tensor"]: r for r in csv.DictReader(f)}
if len(rows) != 774:
    raise ValueError("sensitivity coverage")
layout = {}
for model, path in files.items():
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    if tensors.keys() != rows.keys():
        raise ValueError(model)
    layout[model] = {k: v.tensor_type.name for k, v in tensors.items()}
    print(model, path.stat().st_size, flush=True)
result = []
for name, row in rows.items():
    match = re.match(r"blk\.(\d+)\.", name)
    visits = 4 if match and 14 <= int(match[1]) < 38 else 1
    error = float(row["pure_relative_error"])
    result.append(dict(tensor=name, visits_k4=visits, pure_error=error,
                       exposure_score=error*visits,
                       **{model: t[name] for model,t in layout.items()}))
result.sort(key=lambda r: (-r["exposure_score"],r["tensor"]))
with Path("results/v04/inventory.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
