"""Build the release table only from complete CPU runs and the archived BF16 suite."""
import hashlib
import json
from pathlib import Path
from statistics import median

from smoke import CASES, match

root = Path(".local/v03")
files = {"mixed": Path(".local/v02/mixed/select.gguf"),
         "compact": root / "compact.gguf", "head": root / "head.gguf"}
results = {}
for variant, path in files.items():
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    scores = {}
    for k in range(1, 5):
        report = json.loads((root / "quality" / variant / f"cpu-k{k}-12.json").read_text())
        bf16 = json.loads(Path(f"results/bf16/k{k}.json").read_text())
        if (report["model_sha256"] != digest or report["device"] != "cpu"
                or report["loops"] != k or report["exit_code"] != 0):
            raise ValueError((variant, k))
        rows = []
        for (name, _, target), row, ref in zip(CASES, report["cases"], bf16["cases"], strict=True):
            if (row["id"] != name or ref["id"] != name or row["finish"] != "stop"
                    or row["finite_top_logprobs"] <= 0 or row["correct"] != match(row["answer"], target)):
                raise ValueError((variant, k, name))
            rows.append(dict(case=name, answer=row["answer"], correct=row["correct"],
                             bf16=ref["answer"], seconds=row["seconds"]))
        score = sum(row["correct"] for row in rows)
        scores[k] = dict(correct=score, median_seconds=median(row["seconds"] for row in rows),
                         seconds_per_correct=round(sum(row["seconds"] for row in rows)/score, 4),
                         cases=rows)
        print(variant, k, score, scores[k]["median_seconds"],
              [r["case"] for r in rows if not r["correct"]], flush=True)
    results[variant] = dict(bytes=path.stat().st_size, sha256=digest, loops=scores)
Path("results/v03/quality.json").write_text(json.dumps(results, indent=2) + "\n")
