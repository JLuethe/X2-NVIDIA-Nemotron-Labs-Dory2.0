"""Compare deterministic X2 runs and account for four-loop DSP batch gaps."""
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median

root = Path(".local/v04/overhead")


def trace(path):
    cpu = Counter()
    samples = []
    dispatches = []
    current = None
    batches = []
    for line in path.open(errors="replace"):
        node = re.search(r"node # *\d+ \( *([^)]*)\): .*?\[  CPU +\] use=", line)
        if node:
            cpu[node[1]] += 1
        if " profile-op " not in line:
            continue
        record = line.split(" profile-op ", 1)[1]
        op, args, shape, *_ = record.split("|")
        if op == "OPBATCH":
            latest = tuple(map(int, re.search(r"usec (\d+) cycles (\d+) start (\d+)", record).groups()))
            if current is not None:
                batches.append(latest)
        if op == "GET_ROWS" and args.startswith("token_embd.weight"):
            if current is not None:
                raise ValueError("incomplete decode")
            if " x 1:1 -> " in shape:
                current = Counter()
                batches = [latest]
        if current is None:
            continue
        current[op] += 1
        if op == "MUL_MAT" and args.startswith("output.weight"):
            if current["GATED_DELTA_NET+CPY"] != 56:
                raise ValueError(current)
            dispatches.append({op: current[op] for op in ("GATED_DELTA_NET+CPY", "SWIGLU+RMS_NORM", "REGLU")})
            rate = sum(b[1] for b in batches)/sum(b[0] for b in batches)
            gaps = [(b[2]-a[2]-a[1])/rate for a,b in zip(batches,batches[1:])]
            samples.append((len(batches),sum(gaps),sum(b[0] for b in batches)))
            current = None
    if len(samples) != 21 or len({s[0] for s in samples}) != 1:
        raise ValueError((path, len(samples)))
    if any(row != dispatches[0] for row in dispatches):
        raise ValueError("inconsistent decode dispatch")
    return dict(dispatch_per_token=dispatches[0], cpu_nodes_across_logged_graphs=cpu, tokens=len(samples), batches=samples[0][0],
                median_gap_us=round(median(s[1] for s in samples),2),
                median_batch_us=median(s[2] for s in samples))


def compare(k, modes):
    ref = None
    results = {}
    for label, folder, build, suffix in modes:
        path = folder / f"rect-{build}-htp-k{k}-quick{suffix}.json"
        d = json.loads(path.read_text())
        trials = d["cases"]
        if d["exit_code"] or [c["warmup"] for c in trials] != [True,False,False]:
            raise ValueError(path)
        ids = [c["tokens"] for c in trials]
        if any(len(t)!=8 for t in ids):
            raise ValueError(path)
        sig = d["model_sha256"], d["fastrpc"], d["input"], ids
        if ref is not None and sig != ref:
            raise ValueError(f"mismatch {path}: {ids} vs {ref[-1]}")
        ref = sig
        timed = trials[1:]
        results[label] = dict(decode_tps=round(median(c["timings"]["predicted_per_second"] for c in timed),3),
                              prompt_ms=round(median(c["timings"]["prompt_ms"] for c in timed),3),
                              wall_ms=round(median(c["wall_ms"] for c in timed),3),
                              graph=d.get("graph_lib"), dsp=d["dsp"])
    return results


if __name__ == "__main__":
    hardware = root.parent / "hardware"
    modes = [("prefill",hardware,"prefill",""),("last",hardware,"last-dma","-graph"),
             ("all",root/"fast","last-dma","-features"),("decode",root/"decode","last-dma","-decode-features")]
    modes.append(("fused",root/"fused","glu-dma","-glu"))
    results = {}
    for k in range(1,5):
        row = results[k] = compare(k,modes)
        print(k, [(key,val["decode_tps"],val["prompt_ms"]) for key,val in row.items()])

    control = [modes[1]]
    wide = compare(4, control + [("wide",root/"wide","last-dma","-features")])
    serial = compare(4, control + [("serial",root/"serial","last-dma","-features")])
    profiles = {}
    for name,build,suffix in [("control","last-dma","-graph"), ("split","last-dma","-features"),
                              ("single","last-dma","-features"), ("fused-trace","glu-dma","-glu")]:
        compare(4, control + [(name,root/name,build,suffix)])
        profiles[name] = trace(root/name/"k4.log")
    if profiles["fused-trace"]["dispatch_per_token"]["SWIGLU+RMS_NORM"] != 56:
        raise ValueError("missing RMS fusion")
    report = dict(timings=results, serial=serial["serial"], wide=wide["wide"], traces=profiles)
    report["questions"] = {}
    for label, _, build, suffix in (modes[1], modes[3], modes[4]):
        path = root/"questions"/f"rect-{build}-htp-k4-4{suffix}.json"
        data = json.loads(path.read_text())
        cases = data["cases"]
        if data["exit_code"] or len(cases) != 4 or not all(c["correct"] for c in cases):
            raise ValueError(path)
        report["questions"][label] = {c["id"]:c["answer"] for c in cases}
    Path("results/v04/features.json").write_text(json.dumps(report, indent=2)+"\n")
