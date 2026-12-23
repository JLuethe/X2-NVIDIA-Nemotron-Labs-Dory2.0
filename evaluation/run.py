"""Evaluate the frozen preview on private local servers. Resume completed requests."""

import hashlib
import json
import sys
import time
from http.client import HTTPException
from pathlib import Path

from score import score

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from phase1 import server


def run(k):
    out = Path(f".local/study/heldout-k{k}.jsonl")
    done = (
        [json.loads(s)["id"] for s in out.read_text().splitlines()]
        if out.exists()
        else []
    )
    assert done == list(range(1, len(done) + 1))
    if len(done) == 400:
        return
    cases = list(
        map(json.loads, Path("evaluation/heldout.jsonl").read_text().splitlines())
    )
    with server("rect", k) as infer, out.open("a") as stream:
        for case in cases[len(done) :]:
            turns = [
                {"role": role, "content": content}
                for role, content in zip(("user", "assistant"), case["history"])
            ]
            turns.append({"role": "user", "content": case["prompt"]})
            start = time.monotonic()
            row = {"id": case["id"], "group": case["group"], "correct": False}
            try:
                reply = infer(turns)
                choice = reply["choices"][0]
                answer = choice["message"]["content"]
                row.update(
                    finish=choice["finish_reason"],
                    tokens=reply["usage"]["completion_tokens"],
                    answer=answer,
                )
                row["correct"] = choice["finish_reason"] == "stop" and score(
                    case, answer
                )
            except (
                OSError,
                HTTPException,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                row["error"] = type(exc).__name__
            row["seconds"] = round(time.monotonic() - start, 6)
            print(json.dumps(row), file=stream, flush=True)
            if case["id"] % 25 == 0:
                print(k, case["id"], flush=True)


if __name__ == "__main__":
    for line in Path("evaluation/SHA256SUMS").read_text().splitlines():
        digest, path = line.split()
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    for k in range(1, 5):
        run(k)
