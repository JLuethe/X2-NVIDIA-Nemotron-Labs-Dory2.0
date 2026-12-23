"""Host-only algebra check for Dory's three steps and candidate matrix layouts."""
import json
import numpy as np

rng = np.random.default_rng(42)
cases = 1024
# Two independent heads with separate keys, decay, value and gain.
shape = (cases, 2, 32, 64)
state = rng.standard_normal(shape, dtype=np.float32) * .01
state[:cases//2] = 0
padded = np.pad(state, ((0, 0), (0, 0), (0, 32), (0, 0)))
merged = state.reshape(cases, 64, 64).copy()
reference = state.astype(np.float64)
peak = dict(state=0., output=0., pad=0., pack=0., packed_output=0.)
for t in range(6):
    def unit():
        x = rng.standard_normal((cases, 2, 64), dtype=np.float32)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)
    k, q = unit(), unit()
    v = rng.standard_normal((cases, 2, 32), dtype=np.float32)
    beta = rng.random((cases, 2, 1), dtype=np.float32)
    decay = np.exp(-rng.random((cases, 2, 1), dtype=np.float32)) if t % 3 == 0 else np.ones_like(beta)

    def update(s, value):
        prior = s * decay[..., None]
        delta = (value - (prior @ k[..., None])[..., 0]) * beta
        return prior + delta[..., None] * k[:, :, None, :]

    reference = update(reference, v.astype(np.float64))
    full = (reference @ q[..., None])[..., 0] / 8
    state = update(state, v)
    padded = update(padded, np.pad(v, ((0, 0), (0, 0), (0, 32))))
    # A single shared key cannot be assumed. Take the matching half of each
    # of the two prediction columns, then apply two disjoint rank-one updates.
    prior = merged * np.repeat(decay, 32, axis=1)
    pred = prior @ k.transpose(0, 2, 1)
    half = np.stack((pred[:, :32, 0], pred[:, 32:, 1]), axis=1)
    correction = (v - half) * beta
    block = np.zeros((cases, 64, 2), np.float32)
    block[:, :32, 0], block[:, 32:, 1] = correction[:, 0], correction[:, 1]
    merged = prior + block @ k
    peak["state"] = max(peak["state"], float(np.max(np.abs(state-reference))))
    peak["pad"] = max(peak["pad"], float(np.max(np.abs(padded[:, :, :32]-state))))
    peak["pack"] = max(peak["pack"], float(np.max(np.abs(merged.reshape(shape)-state))))
    if t % 3 == 2:
        out = (state @ q[..., None])[..., 0] / 8
        both = merged @ q.transpose(0, 2, 1)
        selected = np.stack((both[:, :32, 0], both[:, 32:, 1]), axis=1) / 8
        peak["output"] = max(peak["output"], float(np.max(np.abs(out-full))))
        peak["packed_output"] = max(peak["packed_output"], float(np.max(np.abs(selected-full))))
if not all(0 <= error < 1e-5 for error in peak.values()):
    raise ValueError(peak)
print(json.dumps(dict(host="numpy", cases=cases, steps=6, max_abs=peak), indent=2))
