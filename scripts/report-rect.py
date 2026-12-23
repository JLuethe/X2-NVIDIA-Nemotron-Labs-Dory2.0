"""Summarize operator accuracy, answer agreement, and matched inference timings."""
import csv
import json
import os
from pathlib import Path
from statistics import median

root = Path(os.getenv("DORY_RESULTS", ".local/results/rect"))


def read(path):
    run = json.loads(path.read_text())
    if run["exit_code"] != 0:
        raise ValueError(f"Unclean exit in {path}")
    return run


rows = list(csv.DictReader((root / "errors.csv").open()))
if len(rows) != 34:
    raise ValueError("incomplete operator results")
report = {"operator_cases": len(rows)}
for metric in ("max_output_error", "max_state_error"):
    report[metric] = max(float(r[metric]) for r in rows)
report["rectangular_profile_records"] = sum(
    "hvx-64x32-scalar" in s for s in (root / "rect.trace").read_text().splitlines())
report["checks"] = []
for k in range(1, 5):
    a = read(Path(f"results/x2/htp-k{k}-12.json"))
    b = read(root / f"rect-htp-k{k}-12.json")
    if a["model_sha256"] != b["model_sha256"] or len(b["cases"]) != 12:
        raise ValueError("unmatched smoke inputs")
    changes = [x["id"] for x,y in zip(a["cases"], b["cases"], strict=True)
               if (x["id"], x["answer"]) != (y["id"], y["answer"])]
    report["checks"].append(dict(loops=k, correct=sum(x["correct"] for x in b["cases"]),
                                 changed=changes))
report["timings"] = []
for k in (1, 2):
    base, rect = [read(root / f"{prefix}htp-k{k}-bench.json") for prefix in ("","rect-")]
    if base["input"] != rect["input"] or base["model_sha256"] != rect["model_sha256"]:
        raise ValueError("unmatched timing inputs")
    for variant,run in (("fast",base), ("rect",rect)):
        samples = [x["timings"] for x in run["cases"] if not x["warmup"]]
        if len(samples) != 3:
            raise ValueError("incomplete timing run")
        report["timings"].append(dict(loops=k, variant=variant,
            prompt_tps=round(median(t["prompt_per_second"] for t in samples),2),
            decode_tps=round(median(t["predicted_per_second"] for t in samples),2),
            combined_ms=round(median(t["prompt_ms"] + t["predicted_ms"] for t in samples),2)))
print(json.dumps(report, indent=2))
