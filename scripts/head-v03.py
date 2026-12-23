"""Swap only the output head. Keep every other tensor byte-identical."""
from pathlib import Path

import gguf
import numpy as np
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata
from smoke import sha

root = Path(".local/v03")
base = root / "compact.gguf"
source = Path(".local/v02/mixed/select.gguf")
if sha(source) != "7f5f6ccdbeae3c09c3576bba0ef7c856b23b898fdd89747802bc6dee30367aa3":
    raise ValueError("expected v0.2 mixed")
compact = gguf.GGUFReader(base)
mixed = gguf.GGUFReader(source)
head = next(t for t in mixed.tensors if t.name == "output.weight")
idx = next(i for i, t in enumerate(compact.tensors) if t.name == head.name)
old = compact.tensors[idx]
if (head.tensor_type != gguf.GGMLQuantizationType.Q8_0 or
        old.tensor_type != gguf.GGMLQuantizationType.Q4_0 or
        tuple(old.shape) != tuple(head.shape) or len(compact.tensors) != 774):
    raise ValueError("unexpected layout")
compact.tensors[idx] = head
tmp = root / "head.tmp.gguf"
writer = gguf.GGUFWriter(tmp, "dory2", endianess=compact.endianess)
copy_with_new_metadata(compact, writer, {
    "general.name": MetadataDetails(gguf.GGUFValueType.STRING, "Dory2.0 4B X2 Q8 Head v0.3")
}, [k for k in compact.fields if k.startswith("quantize.imatrix.")])
check = gguf.GGUFReader(tmp)
for actual, expected in zip(check.tensors, compact.tensors, strict=True):
    if (actual.name != expected.name or actual.tensor_type != expected.tensor_type or
            tuple(actual.shape) != tuple(expected.shape) or not np.array_equal(actual.data, expected.data)):
        raise ValueError(expected.name)
dest = tmp.replace(root / "head.gguf")
print(dest.stat().st_size, sha(dest))
