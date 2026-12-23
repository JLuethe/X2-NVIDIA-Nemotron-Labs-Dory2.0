"""Create a private one-loop draft or a two-loop verifier with native depth."""

import argparse

import os
import subprocess
import tempfile
from pathlib import Path

import gguf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--verifier", action="store_true")
loops = 2 if parser.parse_args().verifier else 1
source = Path(os.environ.get("DORY_MODEL", ".local/dory-x2-loop-q8.gguf"))
dest = Path(".local/v04/verify2.gguf" if loops == 2 else ".local/v02/draft.gguf")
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
    field.parts[field.data[0]][0] = loops
    f.data.flush()
    if gguf.GGUFReader(p).fields["dory2.num_loops"].contents() != loops:
        raise ValueError("bad draft")
    p.replace(dest)
