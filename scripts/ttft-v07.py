"""Measure client time to first nonempty streamed text on a warm server."""
import json
import os
from pathlib import Path
from time import perf_counter
import phase1

out = Path(".local/v07/ttft") / os.environ["DORY_GRAPH"]
read = phase1.read_stream
samples = []


def timed_stream(response):
    def observe():
        for line in response:
            if not first and line.startswith(b"data: ") and line[6:].strip() != b"[DONE]":
                choices = json.loads(line[6:]).get("choices")
                if choices and choices[0]["delta"].get("content"):
                    first.append(perf_counter())
            yield line
    return read(observe())


phase1.read_stream = timed_stream
with phase1.server("rect", 4, build="rect-hmx-dma", log_dir=out,
                   stream=True, max_tokens=10, verbose=True) as infer:
    for a in (15, 16, 17, 18, 19, 20):
        turns = [dict(role="user", content=f"What is {a}+25? Reply with the number only.")]
        if a >= 19:
            turns += [dict(role="assistant", content=str(a+25)),
                      dict(role="user", content="Add one to that. Just the number.")]
        first = []
        start = perf_counter()
        reply = infer(turns)["choices"][0]
        samples.append(dict(ms=round(1000*(first[0]-start), 2), turns=len(turns),
                            answer=reply["message"]["content"].strip(), target=str(a+25+int(a>=19))))
(out/"samples.json").write_text(json.dumps(samples,indent=2)+"\n")
