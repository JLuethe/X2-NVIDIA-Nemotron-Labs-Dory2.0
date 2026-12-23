"""Read tensor formats back from experimental files using the pinned gguf-py."""

import json
from collections import Counter
from pathlib import Path

import gguf

p = Path(".local/study")
rows = {}
for f in sorted(p.glob("*.manifest.json")):
    row = json.loads(f.read_text())
    name = f.name.split(".")[0]
    model = gguf.GGUFReader(str(p / (name + ".gguf")))
    assert len(model.tensors) == 774
    row["types"] = dict(Counter(t.tensor_type.name for t in model.tensors))
    rows[name] = row
print(json.dumps(rows, indent=2))
