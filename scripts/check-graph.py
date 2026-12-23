"""Compare deterministic token IDs on CPU with and without the isolated Dory graph."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(".local/v04/graph").resolve()
server = Path(".local/build/bin/llama-server")
for k in (1, 2, 3, 4):
    control = None
    for build in ("baseline", "candidate"):
        out = root / build
        out.mkdir(exist_ok=True)
        env = dict(os.environ, DORY_MODEL=".local/v03/head.gguf", THREADS="4",
                   DORY_RESULTS=str(out), DORY_LOG=str(out / f"k{k}.log"),
                   DORY_CACHE="per_loop")
        if build == "candidate":
            env["LD_LIBRARY_PATH"] = f"{root}:{server.parent.resolve()}"
        loaded = subprocess.check_output(["ldd", str(server)], env=env, text=True)
        if (str(root / "libllama.so.1") in loaded) != (build == "candidate"):
            raise ValueError("unexpected library path")
        subprocess.run([sys.executable, "scripts/cool-run.py", "timeout", "-k", "2", "25",
                        "taskset", "-c", "0-3", sys.executable, "scripts/x2.py", "cpu",
                        "--loops", str(k), "--quick"], env=env, check=True)
        result = json.loads((out / f"cpu-k{k}-quick.json").read_text())
        ids = [row["tokens"] for row in result["cases"]]
        if len(ids) != 3 or any(len(row) != 8 for row in ids):
            raise ValueError("incomplete generation")
        if control is not None and ids != control:
            raise ValueError(f"mismatch at {k} loops")
        control = ids
    print(k, "matched", flush=True)
