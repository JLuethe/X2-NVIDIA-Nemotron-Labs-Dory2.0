"""Build experimental GGUFs from the original BF16 file, never from a quant."""

import json
import shutil
import subprocess
from pathlib import Path

from smoke import sha

root = Path(".local/study")
root.mkdir(exist_ok=True)
source = Path(".local/dory-bf16.gguf")
if sha(source) != "9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17":
    raise ValueError("BF16 hash")
base = ["--tensor-type", "(loop_|state_update).*[.]weight$=q8_0"]
attn = "blk[.](5|12|19|26|33|42)[.]attn_.*[.]weight$=q8_0"
variants = {
    "pure": ["--pure"],
    "km": [],
    "q8": [],
    "q5rec": [
        "--tensor-type",
        "blk[.](1[4-9]|2[0-9]|3[0-7])[.](attn_.*|ssm_out|ffn_.*)[.]weight$=q5_0",
        *base,
    ],
    "attention": [*base, "--tensor-type", attn],
    "gdp": [*base, "--tensor-type", ".*[.]ssm_.*[.]weight$=q8_0"],
    "head": [*base, "--output-tensor-type", "q8_0"],
    "embedding": [*base, "--token-embedding-type", "q8_0"],
}
variants["q6rec"] = [a.replace("q5_0", "q6_k") for a in variants["q5rec"]]
for name, args in variants.items():
    out = root / f"{name}.gguf"
    record = root / f"{name}.manifest.json"
    if (
        record.exists()
        and out.exists()
        and sha(out) == json.loads(record.read_text())["sha256"]
    ):
        continue
    if shutil.disk_usage(root).free < 12 * 1024**3:
        raise RuntimeError("low disk space")
    cmd = [
        ".local/build/bin/llama-quantize",
        *args,
        str(source),
        str(out),
        {"km": "Q4_K_M", "q8": "Q8_0"}.get(name, "Q4_0"),
        "8",
    ]
    with (root / f"{name}.log").open("w") as log:
        status = subprocess.run(cmd, stdout=log, stderr=log, check=False)
    print(name, status.returncode, flush=True)
    if status.returncode == 0:
        record.write_text(
            json.dumps(
                {"command": cmd, "bytes": out.stat().st_size, "sha256": sha(out)},
                indent=2,
            )
            + "\n"
        )
