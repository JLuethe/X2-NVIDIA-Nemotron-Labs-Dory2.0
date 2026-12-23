"""Short answer-only checks on the CPU. No generated code runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from phase1 import server

cases = [
    ("tiles", "Six rows of 13 tiles. Remove 15 and divide the rest equally among 7 people. Tiles per person?", "9"),
    ("stock", "A shop sells one third of 81 pins, then buys 8 more. Pins left?", "62"),
    ("order", "Jo arrived before Lee and after Kim. Who came first?", "Kim"),
    ("algebra", "If 3x+7=40, what is x?", "11"),
    ("python", "Python output? print(sum(i*i for i in range(6) if i%2))", "35"),
    ("cpp", "C++: int a=5; int b=a++; b+=a; Final b?", "11"),
    ("slice", "Python output? print('abcdefgh'[1:7:2])", "bdf"),
    ("repair", "Fix Python xs[2:] to take just the last two items. Return the slice expression.", "xs[-2:]"),
]
parser = argparse.ArgumentParser()
parser.add_argument("model",choices=["bf16","mixed","recurrent","quality"])
parser.add_argument("k",type=int,choices=range(1,5))
parser.add_argument("--start",type=int,default=0)
parser.add_argument("--count",type=int,default=len(cases))
args = parser.parse_args()
root = Path(".local/v07")
out = root/"answers"/args.model/str(args.k)
out.mkdir(parents=True, exist_ok=True)
models = {"bf16":".local/dory-bf16.gguf","mixed":".local/v02/mixed/select.gguf",
          "recurrent":".local/v06/recurrent.gguf","quality":".local/v06/quality.gguf"}
os.environ.update(DORY_MODEL=models[args.model],DORY_CACHE="per_loop",DORY_GRAPH="0")
if args.model == "bf16":
    lib = (root/"neon").resolve()
    os.environ["LD_LIBRARY_PATH"] = str(lib)+":"+str(Path(".local/build/bin").resolve())
    assert str(lib/"libggml-cpu.so.1") in subprocess.check_output(["ldd",".local/build/bin/libllama.so.1"],text=True)
# Resume only missing answers even if an earlier batch stopped mid-write.
done = {p.stem for p in out.glob("*.json")}
if len(done) != args.start or not done <= {row[0] for row in cases}:
    parser.error("Pass --start equal to the number of saved answers for this model and depth")
pending = [row for row in cases if row[0] not in done]
with server("cpu",args.k,log_dir=out,threads="8",max_tokens=12) as infer:
    for name,prompt,target in pending[:args.count]:
        started = time.monotonic()
        reply = infer([dict(role="user",content=prompt+" Reply with only the answer.")])["choices"][0]
        answer = reply["message"]["content"].strip()
        data = dict(name=name,answer=answer,target=target,correct=answer==target and reply["finish_reason"]=="stop")
        tmp = out/(name+".tmp")
        tmp.write_text(json.dumps(data)+"\n")
        tmp.replace(out/(name+".json"))
        print(args.model,args.k,name,answer,round(time.monotonic()-started,2),flush=True)
