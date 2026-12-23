"""Verify the saved X2 artifact against NVIDIA's original GGUF."""
from collections import Counter
import json
from pathlib import Path
import re
from gguf_lab.headers import local_gguf
from smoke import sha

source = Path('.local/dory-bf16.gguf')
candidate = Path('.local/dory-x2-loop-q8.gguf')
before, original_bytes, meta = local_gguf(source)
after, final_bytes, new_meta = local_gguf(candidate)
if meta != new_meta:
    raise ValueError('Architecture metadata mismatch')
by_name = {t.name: t for t in after}
if len(before) != len(after) or len(by_name) != len(before):
    raise ValueError('Invalid tensor count')
for t in before:
    saved = by_name[t.name]
    dtype = t.dtype
    if dtype == 'BF16':
        if t.name == 'output.weight':
            dtype = 'Q6_K'
        elif re.search(r'(loop_|state_update).*[.]weight$', t.name):
            dtype = 'Q8_0'
        else:
            dtype = 'Q4_0'
    if saved.shape != t.shape or saved.dtype != dtype:
        raise ValueError(f'{t.name} expected {dtype} {t.shape}, found {saved}')
print(json.dumps(dict(source_bytes=original_bytes, source_sha256=sha(source),
                      candidate_bytes=final_bytes, candidate_sha256=sha(candidate),
                      tensor_count=len(after), original_types=Counter(t.dtype for t in before),
                      final_types=Counter(t.dtype for t in after)), indent=2))
