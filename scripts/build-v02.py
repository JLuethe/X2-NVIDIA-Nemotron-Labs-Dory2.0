"""Select whole BF16-derived tensors and their corresponding calibration entries."""

import argparse
import csv
import json
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata
from smoke import sha

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--mixed", action="store_true", help="Additional selective Q5 and Q6 trial"
)
args = parser.parse_args()
root = Path(".local/study")
out = Path(".local/v02")
if args.mixed:
    out = out / "mixed"
out.mkdir(exist_ok=True)
scores = json.loads(Path("results/overnight/variants.json").read_text())
with open("results/recovery/weighted.csv") as f:
    choices = {r["tensor"]: float(r["difference"]) < 0 for r in csv.DictReader(f)}
if len(choices) != 308:
    raise ValueError("incomplete screen")


def read(name):
    if name == "select":
        p = out.parent / "select.gguf"
        if sha(p) != "12ca535ae8f3407ed0cc0687c0710bfd5c07d9c3756bc9fee6984b9330a510c5":
            raise ValueError("build the standard v0.2 candidate first")
        return gguf.GGUFReader(p)
    p = root / (name + ".gguf")
    if name in scores and sha(p) != scores[name]["sha256"]:
        raise ValueError(name)
    return gguf.GGUFReader(p)


def merge(names, dest, select, arch):
    readers = [read(name) for name in names]
    base = readers[0]
    tables = [{t.name: t for t in r.tensors} for r in readers]
    if any(t.keys() != tables[0].keys() for t in tables):
        raise ValueError("mismatched tensors")
    selected = {}
    for i, t in enumerate(base.tensors):
        j = select(t.name)
        x = tables[j][t.name]
        if tuple(x.shape) != tuple(t.shape):
            raise ValueError(t.name)
        base.tensors[i] = x
        selected[t.name] = names[j]
    tmp = dest.with_suffix(".tmp.gguf")
    writer = gguf.GGUFWriter(tmp, arch, endianess=base.endianess)
    meta = {}
    if arch != "imatrix":
        meta["general.name"] = MetadataDetails(
            gguf.GGUFValueType.STRING, "Dory2.0 4B X2 Select v0.2"
        )
    copy_with_new_metadata(
        base,
        writer,
        meta,
        [k for k in base.fields if k.startswith("quantize.imatrix.")],
    )
    check = gguf.GGUFReader(tmp)
    if [(t.name, t.tensor_type, t.data.shape) for t in check.tensors] != [
        (t.name, t.tensor_type, t.data.shape) for t in base.tensors
    ]:
        raise ValueError("GGUF layout")
    tmp.replace(dest)
    return {"bytes": dest.stat().st_size, "sha256": sha(dest), "sources": selected}


def model(name):
    if name in ("output.weight", "blk.39.attn_k.weight"):
        return 2
    return int(choices.get(name, False))


if args.mixed:

    def trial(name):
        return {"blk.18.ssm_out.weight": 2, "blk.30.ssm_out.weight": 1}.get(name, 0)

    weights = merge(["select", "q5rec", "q6rec"], out / "select.gguf", trial, "dory2")
    im = None
else:
    im = merge(
        ["conventional-im", "combined"],
        out / "select-im.gguf",
        lambda n: int(choices[n.rsplit(".", 1)[0]]),
        "imatrix",
    )
    weights = merge(
        ["conventional", "combined-v2", "q8"], out / "select.gguf", model, "dory2"
    )
(out / "manifest.json").write_text(
    json.dumps({"matrix": im, "weights": weights}, indent=2) + "\n"
)
