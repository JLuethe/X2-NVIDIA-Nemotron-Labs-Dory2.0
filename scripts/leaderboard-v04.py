"""Compare complete matched CPU screens. Skip pending model/cache pairs."""
import json
from pathlib import Path
from statistics import median

root = Path(".local/v04/screen")
report = []
data = {}
for folder in sorted(root.glob("*/*")):
    paths = [folder / f"{k}.json" for k in range(1, 5)]
    if not all(p.is_file() for p in paths):
        continue
    samples = [json.loads(p.read_text()) for p in paths]
    first = samples[0]
    for k, s in enumerate(samples, 1):
        if (s["model"] != folder.parent.name or s["cache"] != folder.name or
                s["k"] != k or s["bytes"] != first["bytes"] or min(s["KV"], s["RS"]) <= 0 or
                [r["case"] for r in s["rows"]] != ["slice","math","loop","order"]):
            raise ValueError(folder)
    correct = [sum(r["correct"] for r in s["rows"]) for s in samples]
    seconds = [r["seconds"] for s in samples for r in s["rows"]]
    report.append(dict(model=first["model"], cache=first["cache"], bytes=first["bytes"],
                       correct=correct, solved=sum(correct), median_seconds=median(seconds),
                       seconds_per_correct=round(sum(seconds)/sum(correct), 4) if sum(correct) else None,
                       kv_mib=[s["KV"] for s in samples], rs_mib=[s["RS"] for s in samples]))
    data[str(folder.relative_to(root))] = samples
if not report:
    raise SystemExit("No complete runs yet")
report.sort(key=lambda r: (-r["solved"], r["median_seconds"]))
print(json.dumps(report, indent=2))
Path("results/v04/screen.json").write_text(json.dumps(dict(summary=report, runs=data), indent=2)+"\n")
