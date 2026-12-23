"""Validate the short X2 comparison and publish only metrics and test answers."""
import argparse
import csv
import json
from pathlib import Path
import re
import runpy
from statistics import median

root = Path(".local/v07")
out = Path("results/v07")
out.mkdir(exist_ok=True, parents=True)
dsp = runpy.run_path("scripts/profile-v05.py")["dsp"]


def write(name, obj):
    (out/(name+".json")).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def quick(group, k):
    path, = (root/group).glob(f"*-k{k}-quick-*.json")
    cases = json.loads(path.read_text())["cases"]
    assert [c["warmup"] for c in cases] == [True,False,False]
    assert all(c["timings"]["prompt_n"] == 32 and len(c["tokens"]) == 8 for c in cases)
    return cases


parser = argparse.ArgumentParser()
parser.add_argument("--partial", action="store_true", help="Report only completed measurements")
partial = parser.parse_args().partial
runs = {}
profiles = {}
for group in ("control","pack4","direct","static","dual","phases","fold","pipeline","hmxdecode","decay"):
    runs[group] = {}
    for k in ([4] if group in ("pipeline","hmxdecode","decay") else range(1,5)):
        if partial and not list((root/group).glob(f"*-k{k}-quick-*.json")):
            print("missing",group,k)
            continue
        rows = quick(group,k)
        runs[group][k] = dict(match=[r["tokens"] == c["tokens"] for r,c in zip(rows,quick("control",k))],
                              pp=[round(c["timings"]["prompt_per_second"],3) for c in rows[1:]],
                              tg=[round(c["timings"]["predicted_per_second"],3) for c in rows[1:]])
    path = root/(group+"-profile")/"k4.log"
    if partial and not path.exists():
        continue
    info = dsp(path, expected_batches=1 if group=="fold" else 2)
    info["decode_batches"] = 1 if group=="fold" else 2
    text = path.read_text(errors="replace")
    info["graph_hits"] = {n:[hits.count("1"),len(hits)] for n in ("28","4","1")
                          if (hits:=re.findall(r"Dory graph tokens="+n+r" hit=(\d)",text))}
    for block in (30,18):
        matches = [re.search(r"cycles (\d+) start \d+ mhz ([\d.]+)",line)
                   for line in text.splitlines() if f" profile-op MUL_MAT|blk.{block}.ssm_out.weight x " in line
                   and "|3072:3072 x 3072:1 ->" in line]
        assert len(matches)==84, (group,block,len(matches))
        info[f"blk_{block}_us"] = round(median(int(m[1])/float(m[2]) for m in matches),3)
    profiles[group] = info
    print(group, [round(median(row["tg"]),2) for row in runs[group].values()],
          [k for k,v in runs[group].items() if not all(v["match"])],info["graph_hits"])
write("speed", runs)
write("profile", profiles)
errors = {}
for group in ("control","pack4","pipeline","decay"):
    folder = Path(".local/v05") if group=="control" else root/group
    errors[group] = {}
    for mode in (3,4,5):
        if partial and not list(folder.glob(f"op-{mode}.csv")):
            continue
        with (folder/f"op-{mode}.csv").open() as file:
            rows = list(csv.DictReader(file))
        if partial and not rows:
            continue
        assert len(rows)==59
        errors[group][mode] = {field: max(float(r[field]) for r in rows)
                               for field in ("max_output_error","max_state_error")}
write("errors", errors)
decode = {}
for group, folder in (("hvx",Path(".local/v05")), ("hmx",root/"pipeline")):
    lines = (folder/"op-3.log").read_text(errors="replace").splitlines()
    with (folder/"op-3.csv").open() as file:
        rows = list(csv.DictReader(file))
    calls = [l for l in lines if " profile-op GATED_DELTA_NET" in l]
    assert len(rows) == len(calls) == 59
    decode[group] = []
    for row, line in zip(rows,calls):
        if row["tokens"] != "3":
            continue
        assert f'|64:{row["heads"]}:3:1' in line
        kernel = line.split("|")[-2].split()[0]
        assert kernel.startswith(group)
        decode[group].append(dict(row, kernel=kernel, us=int(re.search(r"usec (\d+)",line)[1])))
write("three-steps",decode)
streams = {}
for graph in ("views","static","dual","phases","fold"):
    if partial and not (root/"ttft"/graph/"samples.json").exists():
        continue
    samples = json.loads((root/"ttft"/graph/"samples.json").read_text())
    assert len(samples)==6
    streams[graph] = samples
write("stream",streams)
answers = {}
for model in ("bf16","mixed"):
    answers[model] = {}
    for k in range(1,5):
        rows = [json.loads(p.read_text()) for p in sorted((root/"answers"/model/str(k)).glob("*.json"))]
        if partial and len(rows)<8:
            continue
        assert len({r["name"] for r in rows})==8
        answers[model][k] = rows
        print(model,k,sum(r["correct"] for r in rows))
write("answers",answers)
