"""Use the same two development prompts on each four-loop backend."""

from phase1 import CASES, server
import json, os, sys
from pathlib import Path

variant, device = sys.argv[1:]
if variant not in (
    "preview",
    "conventional",
    "combined-v2",
    "attention",
    "gdp",
    "q6rec",
    "head",
    "q8",
) or device not in ("cpu", "rect", "bf16"):
    raise ValueError("invalid probe")
if device == "bf16" and variant != "preview":
    raise ValueError("use preview bf16 for the original model")
os.environ["DORY_MODEL"] = (
    ".local/dory-x2-loop-q8.gguf"
    if variant == "preview"
    else f".local/study/{variant}.gguf"
)
os.environ["DORY_CACHE"] = "per_loop"
dest = Path(".local/short/drift") / variant
cases = [CASES[1], json.loads(Path("scripts/prompts.json").read_text())[2]]
rows = []
with server(device, 4, log_dir=dest, build="rect-dma", logprobs=True) as infer:
    for name, prompt, target in cases:
        choice = infer([{"role": "user", "content": prompt}])["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError(choice["finish_reason"])
        answer = choice["message"]["content"].strip()
        tokens = choice["logprobs"]["content"]
        rows.append(
            dict(
                case=name,
                target=target,
                answer=answer,
                top=[
                    {t["token"]: round(t["logprob"], 5) for t in token["top_logprobs"]}
                    for token in tokens[:4]
                ],
            )
        )
        print(variant, device, name, answer, flush=True)
(dest / f"{device}.json").write_text(json.dumps(rows, indent=2) + "\n")
