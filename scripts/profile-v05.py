"""Summarize DSP ticks and matched host queue records. All durations are microseconds."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import json
import re

root = Path(".local/v05")


def dsp(path, *, expected_batches=2):
    passes = []
    current = None
    for line in path.open(errors="replace"):
        if " profile-op " not in line:
            continue
        op, args, shape, types, strides, kernel, timing = line.split(" profile-op ", 1)[1].split("|")[:7]
        us, cycles, start = map(int, re.search(r"usec (\d+) cycles (\d+) start (\d+)", timing).groups())
        if op == "OPBATCH":
            latest = us, cycles, start
            if current is not None:
                batches.append(latest)
            continue
        if op == "GET_ROWS" and args.startswith("token_embd.weight") and " x 1:1 -> " in shape:
            if current is not None:
                raise ValueError("truncated pass")
            current, calls, weights = Counter(), Counter(), Counter()
            batches = [latest]
            hmx = 0
            peak = 0
        if current is None:
            continue
        label = op
        if op.startswith("MUL_MAT"):
            names = args.split(" -> ")[0].split(" x ")
            labels = []
            for name, dims, fmt in zip(names, shape.split(" -> ")[0].split(" x "), types.split(" -> ")[0].split(" x ")):
                if not name.endswith(".weight"):
                    continue
                labels.append(re.sub(r"^blk\.\d+\.", "", name)[:-7])
                if fmt not in ("q4_0","q4_1","q5_0","q6_K","q8_0","f16","f32"):
                    raise ValueError(fmt)
                size = 1
                for dim in dims.split(":"):
                    size *= int(dim)
                weights[name] += int(size * {"q4_0":18,"q4_1":20,"q5_0":22,"q6_K":210/8,"q8_0":34,"f16":64,"f32":128}[fmt] // 32)
            if labels:
                label = "+".join(labels)
        current[label] += cycles
        calls[label] += 1
        if kernel.startswith("hmx"):
            hmx += cycles
        vtcm = re.search(r"vtcm (\d+)",kernel)
        if vtcm:
            peak = max(peak,int(vtcm[1]))
        if op == "MUL_MAT" and args.startswith("output.weight"):
            if calls["GATED_DELTA_NET+CPY"] != 56 or len(batches)!=expected_batches:
                raise ValueError(calls)
            work = sum(batch[0] for batch in batches)
            rate = sum(batch[1] for batch in batches)/work
            gap = sum(b[2]-a[2]-a[1] for a,b in zip(batches,batches[1:]))/rate
            passes.append((current,calls,rate,work,gap,sum(weights.values()),hmx,peak))
            current = None
    if len(passes)!=21:
        raise ValueError(len(passes))
    totals = {}
    for label in passes[0][0]:
        totals[label] = dict(calls=passes[0][1][label],
                             median_us=round(median(r[0][label]/r[2] for r in passes),2))
    return dict(samples=len(passes), median_batch_us=median(r[3] for r in passes),
                median_gap_us=round(median(r[4] for r in passes),2),
                logical_matrix_bytes=passes[0][5],
                logical_GB_s=round(median(r[5]/(r[3]+r[4])/1000 for r in passes),2),
                hmx_tagged_us=median(r[6]/r[2] for r in passes), max_vtcm_bytes=max(r[7] for r in passes),
                operators=dict(sorted(totals.items(),key=lambda p:-p[1]["median_us"])))


def host(path):
    records = []
    for line in path.open(errors="replace"):
        if " X2M " not in line:
            continue
        kind, *fields = line.split(" X2M ",1)[1].split()
        values = list(map(int,fields))
        if kind == "graph":
            records.append(defaultdict(list))
        if records:
            records[-1][kind].append(values)
    # Prompt and decode can have identical node counts. Match the fused batch shape too.
    sizes = Counter(r["graph"][0][0] for r in records if r["graph"][0][1])
    size = sizes.most_common(1)[0][0]
    def signature(r):
        return tuple(s[1] for s in r["submit"])
    shape = Counter(signature(r) for r in records if r["graph"][0][0]==size and r["graph"][0][1]).most_common(1)[0][0]
    rows = [r for r in records if r["graph"][0][0] == size and signature(r) == shape]
    if len(rows)!=21:
        raise ValueError((path,len(rows),sizes))
    misses, hits, times = [], [], defaultdict(list)
    for r in rows:
        _, hit, start, prep = r["graph"][0]
        (hits if hit else misses).append(prep)
        if not r["submit"] or [s[0] for s in r["submit"]] != [s[0] for s in r["reply"]]:
            raise ValueError(r)
        times["graph_to_reply_us"].append(r["reply"][-1][1]-start)
        times["submit_us"].append(sum(s[4] for s in r["submit"]))
        times["reply_wait_us"].append(sum(s[2] for s in r["reply"]))
        times["queue_buffer_bytes"].append(sum(s[2] for s in r["submit"]))
        times["async_get_bytes"].append(sum(s[0] for s in r["get"]))
        times["async_set_bytes"].append(sum(s[0] for s in r["set"]))
        times["batches"].append(len(r["submit"]))
    return dict(nodes=size, hits=len(hits), misses=len(misses), hit_prep_us=median(hits),
                miss_prep_us=median(misses), medians={k:median(v) for k,v in times.items()})


if __name__ == "__main__":
    result = dict(decode=dsp(root/"profile/k4.log"),host={})
    for directory in sorted(root.glob("*/k4.log")):
        if "meter" in directory.parent.name or "compiler" in directory.parent.name:
            result["host"][directory.parent.name] = host(directory)
    if (root/"views-profile/k4.log").exists():
        result["views"] = dsp(root/"views-profile/k4.log")
    Path("results/v05/profile.json").write_text(json.dumps(result,indent=2)+"\n")
