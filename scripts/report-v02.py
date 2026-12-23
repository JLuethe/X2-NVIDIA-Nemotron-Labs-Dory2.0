"""Summarize complete, matched X2 requests. Keep failed loads out of timing rows."""

import json
from pathlib import Path
from statistics import mean

root = Path(".local/v02")
dest = Path("results/v02")
dest.mkdir(exist_ok=True)
report = {}
tokens = None
sha = None
for mode in [
    "cpu",
    "4",
    "8",
    "spec-htp",
    "shared",
    "micro",
    "candidate",
    "mixed-bench",
    "overlap-bench",
]:
    files = sorted((root / mode).glob("*.json"))
    if mode in ("cpu", "4", "8") and len(files) != 4:
        raise ValueError(mode)
    for file in files:
        raw = json.loads(file.read_text())
        micro = mode == "micro"
        n_in, n_out = (4, 2) if micro else (32, 8)
        rows = [row for row in raw["cases"] if not row["warmup"]]
        if not micro:
            if tokens is None:
                tokens = raw["input"]
            if raw["input"] != tokens:
                raise ValueError(file)
        if mode not in ("candidate", "mixed-bench"):
            if sha is None:
                sha = raw["model_sha256"]
            if sha != raw["model_sha256"]:
                raise ValueError(file)
        if raw["exit_code"] != 0 or len(rows) != (1 if micro else 2):
            raise ValueError(file)
        for r in rows:
            t = r["timings"]
            if (t["prompt_n"], t["predicted_n"], t["cache_n"]) != (
                n_in,
                n_out,
                0,
            ) or len(r["tokens"]) != n_out:
                raise ValueError(file)
        label = mode + "/" + file.stem
        report[label] = {
            "loops": raw["loops"],
            "model": raw["model_sha256"],
            "device": raw["device"],
            "dsp": raw.get("dsp"),
            "host": raw.get("host"),
            "prompt_tps": mean(r["timings"]["prompt_per_second"] for r in rows),
            "decode_tps": mean(r["timings"]["predicted_per_second"] for r in rows),
            "wall_ms": mean(r["wall_ms"] for r in rows),
            "samples": rows,
        }
(dest / "benchmarks.json").write_text(json.dumps(report, indent=2) + "\n")
quality = [
    json.loads((root / "quality" / f"k{k}.json").read_text()) for k in range(1, 5)
]
for k, rows in enumerate(quality, 1):
    controls = json.loads((root / "control" / f"k{k}.json").read_text())
    for row, ctrl in zip(rows, controls, strict=True):
        if row["case"] != ctrl["case"] or row["target"] != ctrl["target"]:
            raise ValueError(k)
        row["archived"] = ctrl["archived"]
        row["preview"] = ctrl["preview"]
    trial = root / "mixed-quality" / f"k{k}.json"
    if trial.is_file():
        for row, m in zip(rows, json.loads(trial.read_text()), strict=True):
            if row["case"] != m["case"]:
                raise ValueError(k)
            row["mixed"] = m["mixed"]
(dest / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
for key in ["bf16", "preview", "select"]:
    print(key, sum(r[key] == r["target"] for rows in quality for r in rows))
for label, row in report.items():
    print(label, *[round(row[k], 2) for k in ["prompt_tps", "decode_tps", "wall_ms"]])
