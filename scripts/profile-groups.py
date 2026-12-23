"""Account for four-loop DSP work from the first embedding to the logits projection."""
from collections import Counter
from statistics import median
import json
import re
import sys


def group(op, args):
    if op.startswith("GATED_DELTA_NET"):
        return "GDP state and output"
    if op.startswith("MUL_MAT"):
        for key, label in (("output.weight x result_norm", "LM head"),
                           ("ffn_", "MLP projections"), ("loop_", "conditioning"),
                           ("ssm_out", "GDP output projection"),
                           ("attn_gate", "GDP gates"), ("ssm_alpha", "GDP QKV and alpha"),
                           ("attn_", "other attention projections")):
            if key in args:
                return label
        return "other matrix operations"
    if op in ("CONT", "REPEAT", "CPY", "CONCAT", "PAD"):
        return "data movement"
    if op.startswith("FLASH_ATTN"):
        return "attention kernel"
    if op.startswith("RMS_NORM"):
        return "normalization"
    return "other operators"


reports = []
active = False
for line in sys.stdin:
    if " profile-op " not in line:
        continue
    record = line.split(" profile-op ", 1)[1]
    op, args, shape, *_ = record.split("|")
    usec, cycles, start = map(int, re.search(r"usec (\d+) cycles (\d+) start (\d+)", record).groups())
    if op == "OPBATCH":
        latest = (usec, cycles, start)
        if active:
            batches.append(latest)
        continue
    if op == "GET_ROWS" and args.startswith("token_embd.weight"):
        active = " x 1:1 -> " in shape
        batches = [latest]
        counts = Counter()
        times = Counter()
    if not active:
        continue
    label = group(op, args)
    counts[label] += 1
    times[label] += cycles
    if op == "MUL_MAT" and args.startswith("output.weight"):
        if counts["GDP state and output"] != 56 or len(batches) != 13:
            raise ValueError("incomplete or unexpected configuration")
        active = False
        total = sum(b[0] for b in batches)
        rate = sum(b[1] for b in batches) / total
        cost = {key: round(val/rate, 2) for key,val in times.items()}
        cost["batch time outside recorded operators"] = round(total-sum(cost.values()), 2)
        cost["between batches"] = round(sum(b[2]-a[2]-a[1] for a,b in zip(batches,batches[1:])) / rate, 2)
        if min(cost.values()) < 0:
            raise ValueError("overlapping times")
        reports.append(dict(calls=counts, cost_us=cost))
if len(reports) != 4:
    raise ValueError("expected four single-token samples")
costs = {k: round(median(r["cost_us"][k] for r in reports), 2) for k in reports[0]["cost_us"]}
print(json.dumps(dict(median_us=dict(sorted(costs.items(), key=lambda p:-p[1])), samples=reports), indent=2))
