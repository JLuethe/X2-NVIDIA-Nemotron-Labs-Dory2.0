"""Verify DSP dispatch, state accuracy, and timing for the Dory decode experiment."""

import csv
import json
import re
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1])
summary = {}
reference = None
for build in ["rect-overlap", "rect-decode"]:
    samples = []
    dispatch = []
    for run in range(5):
        prefix = root / (build if not run else f"{build}-{run}")
        with prefix.with_suffix(".csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 35 or any(
            not 0 <= float(row[k]) < 1e-4
            for row in rows
            for k in ("max_output_error", "max_state_error")
        ):
            raise ValueError(prefix)
        if reference is None:
            reference = rows
        if reference != rows:
            raise ValueError(f"error measurements differ in {prefix}")
        parts = (
            prefix.with_suffix(".log").read_text(errors="replace").split("profile-op ")
        )
        ops = [p for p in parts if p.startswith("GATED_DELTA_NET")]
        if len(ops) != 35:
            raise ValueError(prefix)
        times = []
        for i, op in enumerate(ops):
            if i < 24 and (
                "64:96:3:1 " not in op
                or "hvx-64x32" not in op
                or ("+CPY" in op.split("|")[0]) != (i % 12 >= 6)
            ):
                raise ValueError(op[:180])
            us, cycles, start = map(
                int, re.search(r"usec (\d+) cycles (\d+) start (\d+)", op).groups()
            )
            if us <= 0:
                raise ValueError(prefix)
            if run == 0:
                # Staged graphs may repeat trace records from other ops.
                expected = (
                    list(range(256, 352))
                    if build == "rect-decode" and (i < 24 or i in (32, 33))
                    else []
                )
                for action in ["start", "stop"]:
                    events = re.findall(
                        r"HVX_COMP: thread \d+ info (\d+) " + action + r" (\d+)", op
                    )
                    tags = sorted(
                        int(tag)
                        for tag, t in events
                        if int(tag) >= 256 and (int(t) - start) % 2**32 < cycles
                    )
                    if tags != expected:
                        raise ValueError((prefix, i, action, len(tags)))
                dispatch.append(len(tags))
            elif i < 24:
                times.append(us)
        if run:
            samples.append(times)
    summary[build] = {
        "trace_cases": len(rows),
        "dedicated_heads": dispatch,
        "median_us": median(t for row in samples for t in row),
        "staged_copy_median_us": median(t for row in samples for t in row[18:]),
        "runs_us": samples,
    }
print(json.dumps(summary, indent=2))
