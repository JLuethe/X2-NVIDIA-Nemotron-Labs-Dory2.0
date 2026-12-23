"""Summarize per-budget outcomes and verify actual GGUF tensor types and calibration coverage."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import gguf

root = Path('.local/v06')
out = Path('results/v06')
cal = json.loads((root/'imatrix-select.json').read_text())
summary = {k:cal[k] for k in ('source_sha256','combined_sha256','shared','fixed','policy')}
summary["weighting"] = dict(Counter(t['strategy'] for t in cal['stats'].values()))
summary["observations"] = sorted(set(tuple(counts) for counts in cal["counts"].values()))
assert summary["observations"] == [(2432,2432,2432,2432),(2432,4864,7296,9728)]
refs = {}
for k in range(1,5):
    rows = json.loads(Path(f'results/bf16/k{k}.json').read_text())['cases'][:5]
    refs[k] = {r['id']:r['answer'] for r in rows}
summary['bf16_archived'] = refs
for name in ('mixed','recurrent','quality'):
    path = Path('.local/v02/mixed/select.gguf') if name=='mixed' else root/(name+'.gguf')
    with path.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    weights = {t.name:t.tensor_type.name for t in gguf.GGUFReader(path).tensors}
    assert len(weights)==774
    info = dict(bytes=path.stat().st_size,sha256=sha,formats=dict(Counter(weights.values())),scores=[],cases={})
    if name!='mixed':
        missing = re.findall(r'^llama_model_quantize_impl: +([\w.]+\.weight)$',(root/(name+'.log')).read_text(errors='replace'),re.M)
        info['uncalibrated_types'] = dict(Counter(weights[key] for key in missing))
        print(name,info['uncalibrated_types'])
        assert len(set(missing))==159
    for k in range(1,5):
        rows = json.loads((root/'screen'/name/f'{k}.json').read_text())
        assert len(rows)==7 and [r['case'] for r in rows[:5]]==list(refs[k])
        info['scores'].append([sum(r['correct'] for r in rows[:5]),sum(r['correct'] for r in rows[5:])])
        info['cases'][k] = rows
    summary[name] = info
    print(name, info['scores'])
(out/'quality.json').write_text(json.dumps(summary,indent=2)+'\n')
