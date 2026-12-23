"""Check three clean server lifetimes. No fallback, root access or resets."""
import argparse
import json
import os
import time
from pathlib import Path

from phase1 import server, ask


def snapshot():
    holders = set()
    dma = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            for fd in (proc / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                    if target == "/dev/fastrpc-cdsp":
                        holders.add(int(proc.name))
                    if "dmabuf" in target or "dma_buf" in target:
                        dma.add(fd.stat().st_ino)
                except OSError:
                    continue
        except OSError:
            continue
    ref = Path("/sys/module/fastrpc/refcnt")
    return dict(cdsp_owners=sorted(holders), visible_dma_inodes=len(dma),
                driver_refs=int(ref.read_text()) if ref.exists() else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "rect"])
    args = parser.parse_args()
    root = Path(".local/v03/reload") / args.device
    root.mkdir(parents=True, exist_ok=True)
    before = snapshot()
    print(json.dumps(before), flush=True)
    for i in range(3):
        try:
            with server(args.device, 1, build=os.getenv("HTP_BUILD", "rect-eight-dma"),
                        log_dir=root / str(i)) as infer:
                answer, _ = ask(infer, "What is 17 + 25? Reply with the number only.")
                if answer != "42":
                    raise ValueError(answer)
                print(json.dumps(dict(cycle=i+1, answer=answer, active=snapshot())), flush=True)
        finally:
            time.sleep(.25)
            after = snapshot()
            print(json.dumps(after), flush=True)
        if set(after["cdsp_owners"]) - set(before["cdsp_owners"]):
            raise RuntimeError("new CDSP owner remains")
