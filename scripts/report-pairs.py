"""Verify short CPU experiment identity and publish paired timing samples."""
import json
from pathlib import Path
from statistics import median

root = Path(".local/v04")
report = {}
for experiment, budgets in (("graph", [1, 2, 3, 4]), ("draft", [2, 4])):
    pairs = {}
    for k in budgets:
        name = f"cpu-k{k}-quick"
        src = root / experiment
        files = ([src / d / f"{name}.json" for d in ("baseline", "candidate")]
                 if experiment == "graph" else [src / f"{name}{s}.json" for s in ("", "-draft")])
        if not all(p.is_file() for p in files):
            continue
        a, b = [json.loads(p.read_text()) for p in files]
        if (a["model_sha256"] != b["model_sha256"] or a["input"] != b["input"]
                or any(r["loops"] != k or r["device"] != "cpu" or r["exit_code"] != 0 or
                       len(r["cases"]) != 3 for r in (a,b))):
            raise ValueError(files)
        result = dict(sha256=a["model_sha256"], input_ids=a["input"])
        for label, r in zip(("control","candidate"),(a,b)):
            measured = [t for t in r["cases"] if not t["warmup"]]
            if len(measured) != 2:
                raise ValueError("incomplete sample")
            result[label] = dict(tokens=[t["tokens"] for t in r["cases"]],
                                 median_ms=round(median(t["wall_ms"] for t in measured), 3),
                                 median_tps=round(median(t["timings"]["predicted_per_second"] for t in measured), 3))
        result["same_tokens"] = result["control"]["tokens"] == result["candidate"]["tokens"]
        if experiment == "draft":
            for key in ("draft_n","draft_n_accepted"):
                result[key] = sum(t["timings"][key] for t in measured)
        pairs[k] = result
        print(experiment, k, result["same_tokens"], result["control"]["median_ms"],
              result["candidate"]["median_ms"], result.get("draft_n_accepted"), result.get("draft_n"))
    report[experiment] = pairs
Path("results/v04/pairs.json").write_text(json.dumps(report, indent=2) + "\n")
