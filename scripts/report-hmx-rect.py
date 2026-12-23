"""Check dispatch and compare matched, complete X2 runs."""
from pathlib import Path
from statistics import median
import csv
import json
import re

root = Path(".local/v05")
out = Path("results/v05")
out.mkdir(parents=True,exist_ok=True)


def ops(mode):
    with (root/f"op-{mode}.csv").open() as f:
        rows = list(csv.DictReader(f))
    logs = [line for line in (root/f"op-{mode}.log").read_text().splitlines()
            if " profile-op GATED_DELTA_NET" in line]
    if len(rows) != 59 or len(logs) != 59:
        raise ValueError(mode)
    times = {}
    for row, line in zip(rows,logs):
        heads,n = int(row["heads"]),int(row["tokens"])
        path = "hvx-64x32"
        if (mode in (3,4) and n>=8) or (mode==5 and heads==96 and n>=33):
            path = "hmx-rect" if mode==4 else "hmx-padded"
        if f"|{path}-scalar " not in line:
            raise ValueError((mode,heads,n,line[-150:]))
        if heads in (1,2,4,8,96) and row["group"]=="rounding":
            times.setdefault(heads,{})[n]=int(re.search(r"usec (\d+)",line)[1])
        for key in ("max_state_error","max_output_error"):
            if not 0<=float(row[key])<(1e-4 if mode==2 else 0.01):
                raise ValueError(row)
    return dict(timings_us=times, cases=len(rows),
                peak_output=max(float(x["max_output_error"]) for x in rows),
                peak_state=max(float(x["max_state_error"]) for x in rows),
                drift=[{k:r[k] for k in ("tokens","max_output_error","max_state_error")}
                       for r in rows if r["heads"]=="96"])


def load(directory, k, test="quick"):
    path, = (root/directory).glob(f"*-htp-k{k}-{test}-*.json")
    d=json.loads(path.read_text())
    if d["exit_code"] != 0 or d["loops"]!=k or not d["placement"]:
        raise ValueError(path)
    return d


def bench(directory,k,reference):
    d=load(directory,k)
    cases=d["cases"]
    if [r["warmup"] for r in cases]!=[True,False,False] or any(len(r["tokens"])!=8 for r in cases):
        raise ValueError(directory)
    if any(d[key]!=reference[key] for key in ["input","model_sha256","fastrpc"]):
        raise ValueError("unmatched trial")
    match=all(a["tokens"]==b["tokens"] for a,b in zip(cases,reference["cases"]))
    return dict(match=match, decode_tps=round(median(c["timings"]["predicted_per_second"] for c in cases[1:]),3),
                prompt_ms=median(c["timings"]["prompt_ms"] for c in cases[1:]),
                wall_ms=round(median(c["wall_ms"] for c in cases[1:]),3))


if __name__=="__main__":
    results={mode:ops(mode) for mode in (2,3,4,5)}
    if (root/"op-3.csv").read_bytes()!=(root/"op-4.csv").read_bytes():
        raise ValueError("padded and native error measurements differ")
    (out/"operators.json").write_text(json.dumps(results,indent=2)+"\n")
    data={"timings":{}, "probes":{}, "questions":{}}
    for k in range(1,5):
        ref=load("mode-2",k)
        data["timings"][k]={d:bench(d,k,ref) for d in ("mode-2","mode-4","mode-5","learned","views")}
    for d in ["meter-1","meter-2","meter-4","meter-8","learned-meter","threads6","flat","block","fewer","compiler-o3","compiler-lto"]:
        data["probes"][d]=bench(d,4,ref)
    for d in ["questions-2","questions-5","learned-questions","views-questions"]:
        cases=load(d,4,"4")["cases"]
        if len(cases)!=4:
            raise ValueError(d)
        data["questions"][d]={c["id"]:dict(answer=c["answer"],correct=c["correct"]) for c in cases}
    data["screen"] = {}
    for d in ["screen-hvx","screen-views-hvx","screen-views-auto"]:
        entry = load(d,4,"12")
        cases = entry["cases"]
        if len(cases)!=12 or entry["model_sha256"]!=ref["model_sha256"]:
            raise ValueError(d)
        data["screen"][d] = dict(correct=sum(c["correct"] for c in cases),
                                  median_ms=round(median(c["seconds"] for c in cases)*1000,2),
                                  answers={c["id"]:c["answer"] for c in cases})
    data["model_sha256"] = ref["model_sha256"]
    data["rpc_sha256"] = ref["fastrpc"]
    (out/"bench.json").write_text(json.dumps(data,indent=2)+"\n")
