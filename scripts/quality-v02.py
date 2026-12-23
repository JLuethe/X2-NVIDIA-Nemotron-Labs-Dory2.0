"""Paired replay of development prompts with archived BF16 answers."""

import json
import os
import sys
from pathlib import Path

from phase1 import CASES, ask, server

root = Path(".local/v02")
k = int(sys.argv[1])
if sys.argv[2:] not in ([], ["--preview"], ["--mixed"]):
    raise ValueError("unknown variant")
preview = sys.argv[2:] == ["--preview"]
mixed = sys.argv[2:] == ["--mixed"]
folder = root / ("control" if preview else "mixed-quality" if mixed else "quality")
os.environ.update(
    DORY_MODEL=".local/dory-x2-loop-q8.gguf"
    if preview
    else str(root / ("mixed" if mixed else ".") / "select.gguf"),
    DORY_CACHE="per_loop",
    GGML_HEXAGON_GDN_SELECT="2",
)
refs = json.loads(Path("results/phase1/answers.json").read_text())[str(k)]
rows = []
with server("rect", k, build="rect-eight-dma", log_dir=folder) as infer:
    for i, (name, prompt, target) in enumerate(CASES):
        if refs["bf16"][i]["prompt"] != prompt or refs["rect"][i]["prompt"] != prompt:
            raise ValueError("reference mismatch")
        text, _ = ask(infer, prompt)
        rows.append(
            dict(
                case=name,
                target=target,
                bf16=refs["bf16"][i]["answer"],
                archived=refs["rect"][i]["answer"],
                **(
                    {"preview": text}
                    if preview
                    else {"mixed" if mixed else "select": text}
                ),
            )
        )
        print(k, rows[-1], flush=True)
(folder / f"k{k}.json").write_text(json.dumps(rows, indent=2) + "\n")
