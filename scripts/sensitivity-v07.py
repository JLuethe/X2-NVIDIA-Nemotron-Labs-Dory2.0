"""Loop-specific diagonal input energy proxy for the error on sampled projection rows."""
from pathlib import Path
import json
import gguf
import numpy as np


def tensors(name):
    return {t.name: t for t in gguf.GGUFReader(".local/"+name+".gguf").tensors}


ref, base, alt = map(tensors, ["dory-bf16", "v02/mixed/select", "v06/recurrent"])
stats = [tensors(f"v06/im-{k}") for k in range(1,5)]
records = []
for name, t in base.items():
    if not name.startswith("blk.") or not 14 <= int(name.split(".")[1]) < 38:
        continue
    if t.tensor_type == alt[name].tensor_type or name+".in_sum2" not in stats[0]:
        continue
    rows = np.linspace(0, t.data.shape[0]-1, 16, dtype=int)
    def sample(table):
        w = table[name]
        return gguf.dequantize(w.data[rows], w.tensor_type).astype(np.float64)
    target, original, changed = map(sample, (ref,base,alt))
    errors = []
    for s in stats:
        energy = s[name+".in_sum2"].data.astype(float) / s[name+".counts"].data.item()
        denom = (target**2 * energy).sum()
        errors.append([round(float(np.sum((w-target)**2 * energy)/denom), 9)
                       for w in (original,changed)])
    gain = np.subtract(*np.array(errors).T)
    extra = alt[name].n_bytes-t.n_bytes
    records.append(dict(tensor=name, source=t.tensor_type.name, candidate=alt[name].tensor_type.name,
                        extra_bytes=extra, relative_mse=errors,
                        gain_per_MB=round(float(gain.mean()*1e6/extra),10) if extra>0 else None,
                        gain_change_k4_k1=round(float(gain[-1]-gain[0]),9)))
assert records
records.sort(key=lambda r: -(r["gain_per_MB"] or 0))
Path("results/v07/precision.json").write_text(json.dumps(records, indent=2, allow_nan=False)+"\n")
print(len(records), records[0])
