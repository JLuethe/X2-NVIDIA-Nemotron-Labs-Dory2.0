"""Exercise one private two-loop server continuously for an hour."""

import json
import time
from pathlib import Path

from phase1 import CASES, OUT, server


def temperature():
    readings = []
    for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            readings.append(int(path.read_text()) / 1000)
        except (OSError, ValueError):
            continue
    return max(readings, default=None)


def run(infer):
    expected = {}
    requests = tokens = drift = failures = 0
    start = time.monotonic()
    report = 60
    with (OUT / "hour.jsonl").open("w") as stream:
        while True:
            name, prompt, _ = CASES[requests % len(CASES)]
            requests += 1
            try:
                response = infer([{"role": "user", "content": prompt}])
                answer = response["choices"][0]
                tokens += response["usage"]["completion_tokens"]
                if answer["finish_reason"] != "stop":
                    raise ValueError("incomplete answer")
                text = answer["message"]["content"].strip()
                drift += expected.setdefault(name, text) != text
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                print(requests, name, str(exc), flush=True)
                failures += 1
                time.sleep(1)
            elapsed = time.monotonic() - start
            if elapsed >= report or elapsed >= 3600 or requests == 1:
                row = {
                    "seconds": round(elapsed, 3),
                    "requests": requests,
                    "failures": failures,
                    "drift": drift,
                    "completion_tokens": tokens,
                    "tokens_per_second": tokens / elapsed,
                    "hottest_zone_c": temperature(),
                    "baseline": expected,
                }
                print(json.dumps(row), file=stream, flush=True)
                report = (int(elapsed) // 60 + 1) * 60
            if elapsed >= 3600:
                return int(bool(failures or drift))


if __name__ == "__main__":
    with server("rect", 2) as infer:
        raise SystemExit(run(infer))
