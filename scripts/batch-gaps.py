"""Estimate unoccupied intervals between profiled DSP batches in four-loop decode."""
import json
import re
import sys
from statistics import median

rows = []
batches = []
for line in sys.stdin:
    if " profile-op " not in line:
        continue
    op = line.split(" profile-op ", 1)[1]
    if op.startswith("OPBATCH|"):
        match = re.search(r"usec (\d+) cycles (\d+) start (\d+)", op)
        us, cycles, start = map(int, match.groups())
        batches.append((start, start + cycles, us))
    if op.startswith("GET_ROWS|token_embd.weight"):
        batches = batches[-1:]
        single = " x 1:1 -> " in op
        gdp = []
    if op.startswith("GATED_DELTA_NET"):
        gdp.append(int(re.search(r"usec (\d+)", op)[1]))
    if op.startswith("MUL_MAT|output.weight") and single:
        if len(gdp) != 56 or len(batches) < 2:
            raise ValueError("incomplete four-loop trace")
        # Use the aggregate device clock rate, avoiding integer rounding
        # of the reported duration for short batches.
        busy = sum(us for _, _, us in batches)
        rate = sum(end - start for start, end, _ in batches) / busy
        gaps = [round((b[0] - a[1]) / rate, 2) for a, b in zip(batches, batches[1:])]
        if min(gaps) < 0:
            raise ValueError("overlapping or unordered batches")
        rows.append(dict(batches=len(batches), busy_us=busy, clock_mhz=round(rate, 2),
                         gaps_us=gaps, total_gap_us=round(sum(gaps), 2), gdp_us=sum(gdp),
                         head_us=int(re.search(r"usec (\d+)", op)[1])))
if not rows:
    raise ValueError("no single-token passes")
print(json.dumps(dict(samples=rows, medians={key: median(r[key] for r in rows)
                 for key in ("busy_us", "total_gap_us", "gdp_us", "head_us")}), indent=2))
