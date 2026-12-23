"""Compare second moments of identical 16-token BF16 and Q8 Head inputs."""
import csv
from pathlib import Path
import re

import gguf
import numpy as np

root = Path(".local/v04")


def means(variant, k):
    reader = gguf.GGUFReader(root / f"probe-{variant}-{k}.gguf")
    tables = {t.name: t.data for t in reader.tensors}
    values = {}
    for key in tables:
        if not key.endswith(".in_sum2"):
            continue
        name = key.removesuffix(".in_sum2")
        match = re.match(r"blk\.(\d+)\.", name)
        visits = k if match and 14 <= int(match[1]) < 38 else 1
        count = tables[name + ".counts"].item()
        if count != 16 * visits:
            raise ValueError((name, count))
        x = tables[key].astype(np.float64).ravel() / count
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError(key)
        values[name] = x
    if len(values) != 308:
        raise ValueError("incomplete tensor coverage")
    return values


rows = []
for k in range(1, 5):
    a, b = means("dory-bf16", k), means("head", k)
    if a.keys() != b.keys():
        raise ValueError("unmatched tensors")
    errors = []
    for name in sorted(a):
        x, y = a[name], b[name]
        if x.shape != y.shape:
            raise ValueError(name)
        err = np.linalg.norm(y - x) / max(np.linalg.norm(x), 1e-30)
        errors.append(err)
        rows.append([k, name, len(x), err, float(x.max()), float(y.max())])
    print(k, "median relative L2", np.median(errors), "p90", np.percentile(errors, 90))
with Path("results/v04/activation-probe.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["loops","tensor","channels","relative_l2","bf16_max_mean_square","head_max_mean_square"])
    w.writerows(rows)
