"""Reject partial or mismatched row-width experiments before comparing times."""

import sys
import csv
import json
import math
import re
from pathlib import Path
from statistics import median

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".local/study/eight")
samples = {}
for mode in (1, 2):
    for label, n in [
        ("snapshots", 14),
        *([] if root.name == "eight-quick" else [("stress", 1915)]),
        ("seq", 24),
        ("extra", 10),
    ] + [(f"check-{mode}-{i}", 10) for i in range(1, 7)]:
        file = label if label.startswith("check") else f"{label}-{mode}"
        with (root / (file + ".csv")).open() as f:
            cases = list(csv.DictReader(f))
        if len(cases) != n or not all(
            0 <= float(r[key]) < 1e-4
            for r in cases
            for key in ("max_output_error", "max_state_error")
        ):
            raise ValueError(file)
    for run in range(1, 7):
        lines = (root / f"time-{mode}-{run}.txt").read_text().splitlines()
        if len(lines) != 8:
            raise ValueError("trace length")
        for n, line in zip((1, 3, 15, 16, 17, 33, 48, 99), lines):
            shape = line.split("|")[2].split()[0].split(":")
            if int(shape[2] if len(shape) > 2 else 1) != n or "hvx-64x32" not in line:
                raise ValueError(line)
            us = float(re.search(r"usec (\d+)", line)[1])
            if not math.isfinite(us) or us <= 0:
                raise ValueError(line)
            samples.setdefault(n, {}).setdefault(4 * mode, []).append(us)
for times in samples.values():
    times["median_four_us"] = median(times[4])
    times["median_eight_us"] = median(times[8])
print(json.dumps(samples, indent=2))
