"""Make a private copy with a one-loop default for llama.cpp draft-simple."""

import os
import subprocess
import tempfile
from pathlib import Path

import gguf

source = Path(os.environ.get("DORY_MODEL", ".local/dory-x2-loop-q8.gguf"))
dest = Path(".local/v02/draft.gguf")
dest.parent.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
    p = Path(tmp) / "draft.gguf"
    subprocess.run(["cp", "--reflink=auto", source, p], check=True)
    f = gguf.GGUFReader(p, "r+")
    field = f.fields["dory2.num_loops"]
    if (
        field.contents() != 4
        or f.fields["dory2.recurrent_kv_cache_mode"].contents() != "per_loop"
    ):
        raise ValueError("expected four-loop default")
    field.parts[field.data[0]][0] = 1
    f.data.flush()
    if gguf.GGUFReader(p).fields["dory2.num_loops"].contents() != 1:
        raise ValueError("bad draft")
    p.replace(dest)
