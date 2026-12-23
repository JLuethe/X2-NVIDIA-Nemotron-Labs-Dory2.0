"""Score short, deterministic reasoning and code questions without executing model code."""
import argparse
import json
import os
from pathlib import Path
from phase1 import server

from smoke import CASES

root = Path(".local/v06")

cases = CASES[:5] + [
    ("math", "A box has 6 rows of 13 tiles. Remove 15 tiles, then split the rest equally among 7 people. How many tiles per person? Reply with one integer.", "9"),
    ("repair", "Fix this Python expression so it takes the final two items of xs, in their original order, even for an empty list: xs[2:]. Return just the corrected slice expression.", "xs[-2:]"),
]
p = argparse.ArgumentParser()
p.add_argument('variant', choices=['recurrent','quality','mixed'])
p.add_argument('loops', type=int, choices=range(1,5))
args = p.parse_args()
out = root / 'screen' / args.variant
path = {'mixed':Path('.local/v02/mixed/select.gguf')}.get(args.variant,root/(args.variant+'.gguf'))
os.environ.update(DORY_MODEL=str(path), DORY_CACHE='per_loop', DORY_GRAPH='0')
rows = []
with server('cpu', args.loops, log_dir=out, max_tokens=32) as infer:
    for name, question, expected in cases:
        reply = infer([dict(role='user',content=question)])['choices'][0]
        answer = reply['message']['content'].strip()
        rows.append(dict(case=name, answer=answer, expected=expected, correct=answer==expected))
(out / f'{args.loops}.json').write_text(json.dumps(rows, indent=2)+'\n')
print(args.variant,args.loops,sum(x['correct'] for x in rows),flush=True)
