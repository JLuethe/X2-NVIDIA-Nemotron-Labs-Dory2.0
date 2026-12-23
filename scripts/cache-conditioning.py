"""Generate one per-depth FP32 table from the actual Select GGUF weights."""
from pathlib import Path
import argparse
import hashlib
import json
import gguf
import numpy as np

model = Path(".local/v02/mixed/select.gguf")
parser = argparse.ArgumentParser()
parser.add_argument("--fold", action="store_true")
args = parser.parse_args()
out = Path(".local/v07/folded" if args.fold else ".local/v05/constants")
out.mkdir(parents=True, exist_ok=True)
tensors = {t.name:t for t in gguf.GGUFReader(model).tensors}
with model.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()


def load(key):
    t = tensors[key]
    return gguf.dequantize(t.data, t.tensor_type).reshape(tuple(reversed(t.shape))).astype(np.float32)


def embed(t):
    x = np.exp(np.arange(128, dtype=np.float32)*np.float32(-np.log(100)/128))*np.float32(100*t)
    return np.concatenate([np.cos(x), np.sin(x)])


def project(key, x):
    return load(key+".weight") @ x + load(key+".bias")


for depth in range(1, 5):
    table = [np.logaddexp(0, load("state_alpha.weight"))]
    for i in range(depth):
        features = np.concatenate([embed((i+1)/depth),embed(depth/4)])
        up = project("loop_cond_up", features)
        c = project("loop_cond_down", up/(1+np.exp(-up)))
        table.extend([1+project("loop_entry_gamma", c), project("loop_entry_beta", c),
                      project("loop_input_mix", c), (i==0)+project("loop_exit_gate", c)])
        for layer in range(14, 52 if i == depth-1 else 38):
            prefix = f"blk.{layer}.loop_"
            gamma = 1+project(prefix+"gamma", c)
            if args.fold:
                gamma *= load(f"blk.{layer}.attn_norm.weight")
            table.extend([gamma, project(prefix+"beta", c),
                          1+project(prefix+"gate", c), project(prefix+"adapter_gate", c)])
    data = np.concatenate(table).astype("<f4")
    if not np.isfinite(data).all() or data.size != 3072+depth*12288+(24*depth+14)*9472:
        raise ValueError("invalid conditioning table")
    path = out/f"k{depth}.bin"
    path.write_bytes(data.tobytes())
    path.with_suffix(".json").write_text(json.dumps(dict(model=digest, depth=depth,
        digest=hashlib.sha256(data.tobytes()).hexdigest()))+"\n")
    print(depth, data.nbytes)
