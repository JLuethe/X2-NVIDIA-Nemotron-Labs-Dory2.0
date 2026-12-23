"""Sequential backend measurements. Keep raw observations separate by configuration."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

ROOT = Path(".local/study")
ROOT.mkdir(exist_ok=True)


def probe(
    name,
    backend="rect",
    loops=1,
    threads=4,
    affinity=None,
    cache="per_loop",
    variant=None,
    answers=False,
):
    path = ROOT / f"{name}.json"
    if path.exists():
        return
    mode = "cpu" if backend == "cpu" else "htp"
    log = ROOT / f"{name}.server.log"
    env = dict(
        os.environ,
        HTP_BUILD=backend,
        DORY_CACHE=cache,
        DORY_LOG=str(log),
        THREADS=str(threads),
        DORY_RESULTS=str(ROOT / "raw"),
    )
    # Repeated hashing of multi-GB files can leave cached pages in low DMA memory.
    for model in ROOT.glob("*.gguf"):
        with model.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if variant:
        env["DORY_MODEL"] = str(ROOT / f"{variant}.gguf")
    cmd = [sys.executable, "scripts/x2.py", mode, "--loops", str(loops)]
    if not answers:
        cmd.append("--bench")
    if affinity:
        cmd = ["taskset", "-c", affinity, *cmd]
    print(name, flush=True)
    with (ROOT / f"{name}.client.log").open("w") as f:
        proc = subprocess.run(cmd, env=env, stdout=f, stderr=f, check=False)
    if proc.returncode:
        print("failed", name, flush=True)
        return
    prefix = ("rect-" if backend.startswith("rect") else "") + mode
    raw = ROOT / "raw" / f"{prefix}-k{loops}-{'12' if answers else 'bench'}.json"
    data = json.loads(raw.read_text())
    logs = log.read_text(errors="replace")
    if f"cache_mode=str:{cache}" not in " ".join(data["command"]):
        raise RuntimeError("cache mode")
    for kind in ("KV", "RS"):
        values = re.findall(kind + r" buffer size =\s*([\d.]+) MiB", logs)
        data[kind + "_MiB"] = max(map(float, values), default=None)
    data.update(
        backend=backend, threads=threads, affinity=affinity, cache=cache, loops=loops
    )
    if os.getenv("GGML_HEXAGON_MBUF") and mode == "htp":
        data["buffer_limits"] = os.environ["GGML_HEXAGON_MBUF"]
    if answers:
        data["correct"] = sum(row["correct"] for row in data["cases"])
    else:
        trials = [r["timings"] for r in data["cases"] if not r["warmup"]]
        for key in ("prompt_ms", "predicted_ms"):
            data[key] = median(t[key] for t in trials)
        data["total_ms"] = median(t["prompt_ms"] + t["predicted_ms"] for t in trials)
    path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    for group in sys.argv[1:]:
        if group == "cpu-cache":
            for k in range(1, 5):
                for cache in ("per_loop", "last_loop"):
                    probe(
                        f"cpu-cache-{k}-{cache}", "cpu", loops=k, cache=cache, threads=3
                    )
        elif group == "cpu-quality":
            for variant in (
                [None]
                + [
                    n
                    for n in ("conventional", "combined-v2")
                    if (ROOT / f"{n}.gguf").exists()
                ]
                + [p.name.split(".")[0] for p in sorted(ROOT.glob("*.manifest.json"))]
            ):
                probe(
                    f"cpu-answers-{variant or 'preview'}",
                    "cpu",
                    threads=3,
                    variant=variant,
                    answers=True,
                )
        elif group == "cache":
            for k in range(1, 5):
                for cache in ("per_loop", "last_loop"):
                    probe(f"cache-{k}-{cache}", loops=k, cache=cache)
        elif group == "cpu":
            for n in range(1, 19):
                probe(f"cpu-{n}", "cpu", threads=n)
            for mask in ("0-5", "6-11", "12-17", "6-17", "0-11", "0-2,6-8,12-14"):
                probe(
                    f"affinity-{mask}",
                    "cpu",
                    threads=sum(
                        int(b) - int(a) + 1
                        for a, b in (span.split("-") for span in mask.split(","))
                    ),
                    affinity=mask,
                )
        elif group == "lto":
            for k in (1, 2):
                for build in ("rect", "rect-lto"):
                    probe(f"lto-{build}-{k}", build, loops=k)
        elif group == "quality":
            for variant in [None] + [
                p.name.split(".")[0] for p in sorted(ROOT.glob("*.manifest.json"))
            ]:
                probe(f"answers-{variant or 'preview'}", variant=variant, answers=True)
        else:
            raise ValueError(group)
