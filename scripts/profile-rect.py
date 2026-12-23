"""Extract per-operation timings from a GGML_HEXAGON_PROFILE=1 server log."""

import csv
import re
import statistics
import sys
from collections import defaultdict

samples = defaultdict(list)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["index", "node", "steps", "usec", "cycles", "mhz"])
count = 0
for line in sys.stdin:
    if "profile-op GATED_DELTA_NET|" not in line or "|hvx-64x32-" not in line:
        continue
    fields = line.split("|")
    node = fields[1].split(" -> ")[1]
    steps = int(fields[2].split(":")[2])
    timing = re.fullmatch(
        r"usec (\d+) cycles (\d+) start \d+ mhz ([\d.]+)", fields[-1].strip()
    )
    if not timing:
        raise ValueError("unrecognized Hexagon profile format")
    count += 1
    writer.writerow([count, node, steps, *timing.groups()])
    samples[steps].append(int(timing[1]))
if not count:
    raise SystemExit("missing rectangular profile records")
for steps, times in sorted(samples.items()):
    print(
        steps,
        len(times),
        min(times),
        statistics.median(times),
        max(times),
        file=sys.stderr,
    )
