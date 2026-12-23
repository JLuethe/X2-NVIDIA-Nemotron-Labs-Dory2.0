"""Evaluate the frozen preview on private local servers. Resume completed requests."""

import argparse
import hashlib
import json
import os
import sys
import time
from http.client import HTTPException
from pathlib import Path

from score import score

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from phase1 import server


def run(k, device):
    folder = Path(".local/study/eval")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{device}-k{k}.jsonl"
    files = [".local/dory-x2-loop-q8.gguf", ".local/build/bin/llama-server"]
    if device == "rect":
        files.extend(
            [
                ".local/rect/libggml-hexagon.so",
                ".local/rect/dsp/libggml-htp-rect-v81.so",
                ".local/rect/base/bin/libggml-base.so.1",
            ]
        )
    hashes = {}
    for name in files:
        with open(name, "rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        hashes[files[0]]
        != "6a363bbfed3204c91c2ee9258d063034f2e94bf639e7e430ee957ff59a6518a1"
    ):
        raise ValueError("preview hash")
    meta = out.with_suffix(".meta.json")
    if out.exists() and (not meta.exists() or json.loads(meta.read_text()) != hashes):
        raise ValueError("runtime changed")
    meta.write_text(json.dumps(hashes, indent=2) + "\n")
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
    errors = 0
    with server(device, k, log_dir=folder) as infer, out.open("a") as stream:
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
            errors = errors + 1 if "error" in row else 0
            if errors >= 3:
                raise RuntimeError("three consecutive failed requests")
            if case["id"] % 25 == 0:
                print(k, case["id"], flush=True)


if __name__ == "__main__":
    for line in Path("evaluation/SHA256SUMS").read_text().splitlines():
        digest, path = line.split()
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "rect"], default="rect")
    parser.add_argument(
        "--loops", type=int, nargs="+", choices=range(1, 5), default=range(1, 5)
    )
    args = parser.parse_args()
    for key in ("DORY_MODEL", "DORY_CACHE", "DORY_UBATCH"):
        os.environ.pop(key, None)
    for k in args.loops:
        run(k, args.device)
