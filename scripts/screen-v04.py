"""Paired CPU screen. Each invocation uses one model, cache mode and loop count."""
import argparse
import json
import os
import re
from pathlib import Path
import time

from phase1 import server

root = Path(".local/v04")
models = {v: root / (v + ".gguf") for v in ("balanced", "quality", "ultra")}
models.update(head=Path(".local/v03/head.gguf"), q8=Path(".local/study/q8.gguf"))
cases = [
    ("slice", "In Python, what is printed by print('snapdragon'[:4])? Reply only with the output.", "snap"),
    ("math", "Four crates hold 17 pears each. Nine pears spoil. How many remain? Reply only with a number.", "59"),
    ("loop", "Python: x=1\nfor n in [2,3,4]: x=x*n+1\nprint(x)\nReply only with the output.", "41"),
    ("order", "Mia finished before Sol. Ali finished after Sol. Who finished second? Reply only with a name.", "Sol"),
]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("model", choices=models)
p.add_argument("k", type=int, choices=range(1, 5))
p.add_argument("cache", choices=["per_loop", "last_loop"])
args = p.parse_args()
path = models[args.model]
os.environ.update(DORY_MODEL=str(path), DORY_CACHE=args.cache)
out = root / "screen" / args.model / args.cache
rows = []
with server("cpu", args.k, log_dir=out, verbose=True, max_tokens=12) as infer:
    for name, prompt, target in cases:
        start = time.monotonic()
        result = infer([{"role": "user", "content": prompt}])
        duration = time.monotonic() - start
        choice = result["choices"][0]
        text = choice["message"]["content"].strip()
        rows.append(dict(case=name, target=target, answer=text,
                         correct=choice["finish_reason"] == "stop" and text == target,
                         seconds=round(duration, 4), prompt_ms=result["timings"]["prompt_ms"],
                         decode_ms=result["timings"]["predicted_ms"]))
log = (out / f"cpu-{args.k}.log").read_text(errors="replace")
report = dict(model=args.model, bytes=path.stat().st_size, k=args.k, cache=args.cache, rows=rows)
for key in ("KV", "RS"):
    report[key] = max(map(float, re.findall(rf"CPU {key} buffer size =\s*([0-9.]+) MiB", log)))
print(args.model, args.k, args.cache, sum(r["correct"] for r in rows), report["KV"], flush=True)
(out / f"{args.k}.json").write_text(json.dumps(report, indent=2) + "\n")
