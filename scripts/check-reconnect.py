"""Inject a session outage once, then run real CPU and HTP requests."""
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from phase1 import server
from recover import Workers
from snapdragon import snapshot, placement, check_refs

if os.getenv("DORY_GUARDED") != "1":
    raise SystemExit("Run through cool-run.py")
events = []

@contextmanager
def interrupted(device, k, **kwargs):
    events.append(device)
    if len(events) == 1:
        (kwargs["log_dir"] / "rect-1.log").write_text("INIT_CREATE ENOSPC")
        raise RuntimeError("injected session outage")
    with server(device, k, verbose=True, **kwargs) as infer:
        yield infer

before = snapshot()
turns = [{"role":"user","content":"What is 17 + 25? Reply with the number only."}]
with TemporaryDirectory() as logs, patch("recover.server", interrupted), Workers(logs,tokens=6) as worker:
    first = worker.request(1, turns)["message"]["content"].strip()
    assert first == "42" and worker.device == "cpu"
    assert worker.retry_npu()
    turns += [{"role":"assistant","content":first},{"role":"user","content":"Add one to that. Just the number."}]
    second = worker.request(1,turns)["message"]["content"].strip()
    assert events == ["rect","cpu","rect"] and second == "43", (events,second)
    print(placement((Path(logs)/"rect-1.log").read_text(errors="replace"),False))
after = snapshot()
check_refs(before["driver_refs"], after["driver_refs"])
assert not set(after["cdsp_owners"])-set(before["cdsp_owners"])
print("Injected outage, CPU",first,"then NPU",second,"with no new owners or references")
