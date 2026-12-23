"""Estimate worker duty and DMA queue residency from untruncated DSP events."""

import csv
import re
import sys
from collections import defaultdict

events = defaultdict(list)
waits = defaultdict(list)
ops = []
for line in sys.stdin:
    if "profile-op GATED_DELTA_NET|" in line:
        shape = line.split("|")[2].split()[0].split(":")
        n = int(shape[2]) if len(shape) > 2 else 1
        duration, start = map(
            int, re.search(r"cycles (\d+) start (\d+)", line).groups()
        )
        ops.append((n, start, duration))
    m = re.search(
        r"trace-evt (HVX_COMP|DMA): thread (\d+) info (\d+) (start|stop) (\d+)", line
    )
    wait = re.search(
        r"trace-evt HVX_GDN_(PREP|STATE|OUT): thread (\d+) info (\d+) (start|stop) (\d+)",
        line,
    )
    if wait:
        kind, th, tag, action, cycle = wait.groups()
        waits[int(th)].append((int(cycle), kind, tag, action))
    if m:
        kind, th, tag, action, cycle = m.groups()
        events[int(th)].append((int(cycle), kind, tag, action))
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    [
        "steps",
        "op_cycles",
        "hvx_worker_pct",
        "dma_pending_pct",
        "dma_outside_compute_pct",
        "overlap_pct",
        *(["input_pop_pct", "state_pop_pct", "output_drain_pct"] if waits else []),
    ]
)
for n, start, duration in ops:
    totals = defaultdict(int)
    wait_cycles = defaultdict(int)
    for worker in range(8):
        if waits:
            pending = {}
            counts = defaultdict(int)
            for cycle, kind, tag, action in waits[worker]:
                t = (cycle - start) % 2**32
                if t > duration:
                    continue
                if action == "start":
                    assert (kind, tag) not in pending
                    pending[kind, tag] = t
                else:
                    wait_cycles[kind] += t - pending.pop((kind, tag))
                    counts[kind] += 1
            assert not pending and counts == {
                "STATE": 12,
                "OUT": 12,
                "PREP": 12 * ((n + 15) // 16),
            }
        active = set()
        prev = 0
        calls = 0
        for cycle, kind, tag, action in events[worker]:
            t = (cycle - start) % 2**32
            if t > duration:
                continue
            assert t >= prev
            totals[frozenset(a for a, b in active)] += t - prev
            prev = t
            if action == "start":
                assert (kind, tag) not in active
                active.add((kind, tag))
                calls += kind == "HVX_COMP"
            else:
                active.remove((kind, tag))
        if active or calls != 12 * ((n + 15) // 16):
            raise ValueError((n, worker, calls, len(active)))
    h = totals[frozenset(["HVX_COMP"])]
    d = totals[frozenset(["DMA"])]
    both = totals[frozenset(["DMA", "HVX_COMP"])]
    out.writerow(
        [
            n,
            duration,
            *[
                round(100 * x / (duration * 8), 3)
                for x in (
                    h + both,
                    d + both,
                    d,
                    both,
                    *(
                        [wait_cycles[k] for k in ("PREP", "STATE", "OUT")]
                        if waits
                        else []
                    ),
                )
            ],
        ]
    )
