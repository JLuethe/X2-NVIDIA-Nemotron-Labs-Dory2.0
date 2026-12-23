"""Aggregate per-channel importance, normalizing repeated visits before weighting."""

import os
import hashlib
import json
import re
import sys
from pathlib import Path

import gguf
import numpy as np

root = Path(os.environ.get("DORY_IMATRIX_DIR", ".local/study"))
paths = [root / f"im-{k}.gguf" for k in range(1, 5)]


def tensors(path):
    reader = gguf.GGUFReader(str(path))
    result = {}
    invalid = []
    for t in reader.tensors:
        if t.name.endswith((".stats", ".in_sum")):
            if not np.isfinite(t.data).all():
                invalid.append(t.name)
            continue
        if (
            not t.name.endswith((".counts", ".in_sum2"))
            or not np.isfinite(t.data).all()
            or np.any(t.data < 0)
        ):
            raise ValueError(t.name)
        result[t.name] = t.data
    return result, invalid


def write(path, tensors_by_name):
    first = gguf.GGUFReader(str(paths[0]))
    tmp = path.with_suffix(".tmp.gguf")
    writer = gguf.GGUFWriter(tmp, "imatrix")
    writer.add_string("general.type", "imatrix")
    for key in ("imatrix.chunk_size", "imatrix.chunk_count"):
        if key in first.fields:
            writer.add_uint32(key, int(first.fields[key].contents()))
    if "imatrix.datasets" in first.fields:
        writer.add_array(
            "imatrix.datasets", first.fields["imatrix.datasets"].contents()
        )
    for name, data in tensors_by_name.items():
        writer.add_tensor(name, np.array(data, dtype=np.float32, copy=True))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    actual, _ = tensors(tmp)
    if actual.keys() != tensors_by_name.keys() or any(
        not np.array_equal(a, tensors_by_name[k]) for k, a in actual.items()
    ):
        raise ValueError("round trip failed")
    return tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


first, invalid = tensors(paths[0])
baseline = write(root / "conventional-im.gguf", first)
if sys.argv[1:] == ["--baseline"]:
    rows = {key: int(x.item()) for key, x in first.items() if key.endswith(".counts")}
    if (
        len(rows) != 308
        or (
            set(rows.values()) != {384}
            if "DORY_IMATRIX_DIR" not in os.environ
            else len(set(rows.values())) != 1 or min(rows.values()) <= 384
        )
        or any(key.removesuffix(".counts") + ".in_sum2" not in first for key in rows)
    ):
        raise ValueError("unexpected pilot coverage")
    print(
        json.dumps(
            {
                "raw_sha256": sha(paths[0]),
                "clean_sha256": sha(baseline),
                "nonfinite_optional": invalid,
                "observations": rows,
            },
            indent=2,
        )
    )
    sys.exit()
policy = os.getenv("DORY_IMATRIX_POLICY", "equal")
if policy not in ("equal", "deep", "maximum", "select"):
    raise ValueError("unknown policy")
suffix = "" if policy == "equal" else "-" + policy
stats = {}
sources = [first] + [tensors(path)[0] for path in paths[1:]]
if not first or any(s.keys() != first.keys() for s in sources):
    raise ValueError("Mismatched tensor sets")
target = {name: data.copy() for name, data in first.items()}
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
    mean = means.mean(axis=0)
    high = means.max(axis=0)
    weighted = np.average(means, axis=0, weights=[1, 1, 2, 2])
    channel = int(np.argmax(np.ptp(means, axis=0)))
    cv = means.std(axis=0) / np.maximum(mean, 1e-30)
    strategy = policy
    if policy == "select":
        # Concentrate on the largest response if variation is widespread.
        strategy = "maximum" if np.median(cv) > 0.20 else "deep" if recurrent else "equal"
    selected = {"equal": mean, "deep": weighted, "maximum": high}[strategy]
    stats[name] = dict(strategy=strategy, median_cv=float(np.median(cv)),
                       largest_range_channel=channel,
                       mean_squares=means.reshape(4, -1)[:, channel].tolist(),
                       peak_to_mean=float(high.max()/max(mean.mean(), 1e-30)))
    target[field][:] = selected * rows[0]
    if not np.allclose(
        target[field] / rows[0], selected, rtol=1e-6, atol=1e-12
    ):
        raise ValueError("normalization mismatch")
if not shared or not fixed or len(counts) * 2 != len(target):
    raise ValueError("unhandled statistics")
out = write(root / f"combined{suffix}.gguf", target)
report = {
    "source_sha256": [sha(p) for p in paths],
    "combined_sha256": sha(out),
    "counts": counts,
    "shared": len(shared),
    "fixed": len(fixed),
}
if suffix:
    report.update(policy=policy, stats=stats)
(root / f"imatrix{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
