#!/usr/bin/env python3
"""Read-only X2 diagnostics. Optional short, strict model reload checks."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from collections import Counter


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def snapshot():
    holders, dma = set(), set()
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
    zones = {}
    page = os.sysconf("SC_PAGE_SIZE")
    for line in (read("/proc/buddyinfo") or "").splitlines():
        fields = line.split()
        blocks = list(map(int, fields[4:]))
        free = [page * n * (1 << order) for order, n in enumerate(blocks)]
        zones[fields[1].strip(",") + "/" + fields[3]] = dict(
            free_bytes=sum(free), blocks=blocks,
            bytes_in_blocks_ge_2MiB=sum(n for i, n in enumerate(free) if page << i >= 2**21))
    ref = read("/sys/module/fastrpc/refcnt")
    return dict(cdsp_owners=sorted(holders), visible_dma_inodes=len(dma),
                driver_refs=int(ref) if ref else None, physical_memory=zones)


def journal_counts(text):
    maps = re.findall(r"compute-cb@(\d+): failed to map buffer", text)
    # This kernel prints 'unmmap' with two m's and a tab before 'pt'.
    unmaps = re.findall(r"compute-cb@(\d+): unm{1,2}ap\s+pt fd\s*=\s*\d+.*error", text)
    return dict(mapping_failures_by_bank=dict(Counter(maps)),
                unmap_failures_by_bank=dict(Counter(unmaps)),
                fault_lines=sum("fault" in line.lower() for line in text.splitlines()))


def diagnostics():
    devices = Path("/sys/class/remoteproc")
    groups = Path("/sys/kernel/iommu_groups")
    try:
        p = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat",
                            "-g", "fastrpc|iova|smmu.*fault"], capture_output=True,
                           text=True, timeout=5)
        journal = dict(**journal_counts(p.stdout), exit_code=p.returncode)
    except (OSError, subprocess.TimeoutExpired):
        journal = None
    return dict(boot_epoch=next((int(l.split()[1]) for l in (read("/proc/stat") or "").splitlines()
                                if l.startswith("btime ")), None),
                kernel=os.uname().release, page_size=os.sysconf("SC_PAGE_SIZE"),
                cdsp=[read(d / "state") for d in devices.glob("remoteproc*") if read(d/"name") == "cdsp"],
                access=os.access("/dev/fastrpc-cdsp", os.R_OK | os.W_OK),
                dma_debug=os.access("/sys/kernel/debug/dma_buf/bufinfo", os.R_OK),
                iommu=[dict(group=g.name, domain=read(g/"type"), reserved=read(g/"reserved_regions"))
                       for g in sorted(groups.glob("*")) if list((g/"devices").glob("*fastrpc*"))],
                journal=journal, current=snapshot())


def placement(log, hybrid):
    sizes = re.findall(r"HTP0 model buffer size =\s*([0-9.]+) MiB", log)
    layers = re.findall(r"offloaded (\d+)/(\d+) layers", log)
    if not layers or not any(float(size) > 0 for size in sizes):
        raise RuntimeError("no confirmed HTP placement")
    count, total = map(int, layers[-1])
    if not 0 < count <= total or hybrid != (count < total):
        raise RuntimeError(f"unexpected offload {count}/{total}")
    return dict(offloaded=count, total=total, htp_mib=max(map(float, sizes)))


def check_refs(before, after):
    if before is None or after is None:
        raise RuntimeError("FastRPC reference count unavailable")
    if after > before:
        raise RuntimeError(f"FastRPC references increased from {before} to {after}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reload", choices=["cpu", "rect", "hybrid"])
    parser.add_argument("--cycles", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--after-boot", type=int, help="require a later boot than this boot_epoch")
    parser.add_argument("--check-refs", action="store_true", help="fail if global driver references increase after unloading")
    args = parser.parse_args()
    if args.check_refs and args.reload not in ("rect", "hybrid"):
        parser.error("--check-refs requires a hardware reload")
    info = diagnostics()
    print(json.dumps(info), flush=True)
    if args.after_boot is not None and (info["boot_epoch"] or 0) <= args.after_boot:
        raise SystemExit("Still on the same boot")
    if not args.reload:
        return
    if os.getenv("DORY_GUARDED") != "1":
        raise SystemExit("Run active checks via python scripts/cool-run.py timeout 45 python scripts/snapdragon.py ...")
    from phase1 import ask, server
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    device = "cpu" if args.reload == "cpu" else "rect"
    root = Path(".local/v04/reload") / args.reload / str(time.time_ns())
    for i in range(args.cycles):
        before = snapshot()
        try:
            folder = root / str(i)
            with server(device, 1, build=os.getenv("HTP_BUILD", "rect-eight-dma"),
                        low_memory=args.reload == "hybrid", log_dir=folder,
                        verbose=True) as infer:
                answer, _ = ask(infer, "What is 17 + 25? Reply with the number only.")
                if answer != "42":
                    raise ValueError(answer)
                hardware = None
                if device == "rect":
                    log = (folder / "rect-1.log").read_text(errors="replace")
                    hardware = placement(log, args.reload == "hybrid")
                print(json.dumps(dict(cycle=i+1, answer=answer, active=snapshot(),
                                      placement=hardware)), flush=True)
        finally:
            time.sleep(.25)
            after = snapshot()
            print(json.dumps(dict(after=after)), flush=True)
        if args.check_refs:
            check_refs(before["driver_refs"], after["driver_refs"])
        if set(after["cdsp_owners"]) - set(before["cdsp_owners"]):
            raise RuntimeError("new CDSP owner remains")


if __name__ == "__main__":
    main()
