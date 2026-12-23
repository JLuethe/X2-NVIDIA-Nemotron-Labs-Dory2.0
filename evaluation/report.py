"""Independently score a completed run without executing any generated programs."""

import json
import math
import sys
from pathlib import Path

from score import score


def report(path):
    fixtures = list(
        map(json.loads, Path("evaluation/heldout.jsonl").read_text().splitlines())
    )
    rows = list(map(json.loads, path.read_text().splitlines()))
    if len(rows) != 400 or len(fixtures) != 400:
        raise ValueError("incomplete run")
    groups = {}
    for task, row in zip(fixtures, rows, strict=True):
        if row["id"] != task["id"] or row["group"] != task["group"]:
            raise ValueError("order mismatch")
        success = row.get("finish") == "stop" and score(task, row.get("answer", ""))
        if (
            row["correct"] != success
            or not math.isfinite(row["seconds"])
            or row["seconds"] <= 0
        ):
            raise ValueError(row["id"])
        for key in (task["group"], "overall"):
            count = groups.setdefault(
                key,
                {"cases": 0, "correct": 0, "errors": 0, "truncated": 0, "seconds": 0},
            )
            count["cases"] += 1
            count["correct"] += success
            count["errors"] += "error" in row
            count["truncated"] += row.get("finish") == "length"
            count["seconds"] += row["seconds"]
    for value in groups.values():
        value["seconds_per_correct"] = (
            round(value["seconds"] / value["correct"], 5) if value["correct"] else None
        )
        value["seconds"] = round(value["seconds"], 5)
    return groups


if __name__ == "__main__":
    print(
        json.dumps(
            {Path(name).stem: report(Path(name)) for name in sys.argv[1:]}, indent=2
        )
    )
