"""Reproduce one historical GGUF from BF16 and verify its digest before use."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile

root = Path(__file__).resolve().parents[1]
os.chdir(root)
manifest = json.loads(Path("results/rebuild/manifest.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("variant", choices=manifest["outputs"])
parser.add_argument("--test", action="store_true", help="rebuild and verify without installing")
parser.add_argument("--check", action="store_true", help="check prerequisites only")
args = parser.parse_args()
record = manifest["outputs"][args.variant]
dest = Path(record["path"])
source = Path(".local/dory-bf16.gguf")
tool = Path(".local/build/bin/llama-quantize")


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"Digest mismatch for {path}")


if dest.exists() and not (args.test or args.check):
    verify(dest, record["sha256"])
    print("Already verified",dest)
    raise SystemExit
if not tool.is_file():
    raise SystemExit("Build llama-quantize first")
verify(source,manifest["bf16_sha256"])
options = record["options"].copy()
dest.parent.mkdir(exist_ok=True, parents=True)
with TemporaryDirectory(dir=dest.parent) as tmp:
    if "--imatrix" in options:
        idx = options.index("--imatrix")+1
        local = Path(options[idx])
        member = str(local.relative_to(".local"))
        if not local.exists():
            archive = Path(".local/dory-x2-legacy-imatrices.zip")
            verify(archive,manifest["archive_sha256"])
            local = Path(tmp)/local.name
            with zipfile.ZipFile(archive) as z:
                local.write_bytes(z.read(member))
            options[idx] = str(local)
        verify(local,manifest["matrices"][member])
    if args.check:
        print("Inputs verified for",dest)
        raise SystemExit
    if shutil.disk_usage(tmp).free < record["bytes"] + 2**30:
        raise SystemExit("Insufficient free space")
    output = Path(tmp)/dest.name
    subprocess.run([tool,*options,source,output,record["format"],str(record["threads"])],check=True)
    verify(output,record["sha256"])
    if not args.test:
        os.link(output,dest)
    print("Verified",record["sha256"],args.variant)
