"""Inject a startup failure and verify real hybrid placement and cleanup."""
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch

from phase1 import server
from recover import Workers
from snapdragon import snapshot, placement, check_refs

if os.getenv("DORY_GUARDED") != "1":
    raise SystemExit("Use scripts/cool-run.py")
attempts = []


@contextmanager
def inject(device, k, **kwargs):
    attempts.append((device, kwargs["low_memory"]))
    if len(attempts) == 1:
        (kwargs["log_dir"] / f"rect-{k}.log").write_text("injected rpcmem_alloc failed")
        raise RuntimeError("injected allocation failure")
    with server(device, k, verbose=True, **kwargs) as infer:
        yield infer


before = snapshot()
with TemporaryDirectory() as logs, patch("recover.server", inject):
    with Workers(logs, tokens=4) as worker:
        reply = worker.request(1, [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}])
        if attempts != [("rect", False), ("rect", True)] or reply["message"]["content"].strip() != "42":
            raise RuntimeError((attempts, reply))
        print(placement((Path(logs) / "rect-1.log").read_text(errors="replace"), True))
sleep(.25)
after = snapshot()
check_refs(before["driver_refs"], after["driver_refs"])
if set(after["cdsp_owners"]) - set(before["cdsp_owners"]):
    raise RuntimeError("new CDSP owner remains")
print("Injected allocation failure recovered on hybrid, answer 42")
