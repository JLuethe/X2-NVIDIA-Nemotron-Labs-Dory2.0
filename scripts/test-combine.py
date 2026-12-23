"""Check normalization and rejection of missing visits on tiny synthetic matrices."""

import os
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np


def make(path, k, bad=False):
    writer = gguf.GGUFWriter(path, "imatrix")
    for name, rows in [("blk.0.test", 32), ("blk.14.test", 32 * (1 if bad else k))]:
        writer.add_tensor(
            name + ".in_sum2", np.array([[rows * k, rows * k * k]], dtype=np.float32)
        )
        writer.add_tensor(name + ".counts", np.array([rows], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / ".local/study"
    out.mkdir(parents=True)
    for k in range(1, 5):
        make(out / f"im-{k}.gguf", k)
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("combine-imatrix.py").resolve()),
    ]
    subprocess.run(cmd, cwd=tmp, check=True)
    r = json.loads((out / "imatrix.json").read_text())
    assert r["shared"] == r["fixed"] == 1
    for t in gguf.GGUFReader(str(out / "combined.gguf")).tensors:
        if t.name.endswith(".in_sum2"):
            np.testing.assert_allclose(t.data.reshape(-1) / 32, [2.5, 7.5])
    for policy, expected in (("deep", [17/6, 55/6]), ("maximum", [4, 16]), ("select", [4, 16])):
        subprocess.run(cmd, cwd=tmp, check=True, env=dict(os.environ, DORY_IMATRIX_POLICY=policy))
        for t in gguf.GGUFReader(str(out / f"combined-{policy}.gguf")).tensors:
            if t.name.endswith(".in_sum2"):
                np.testing.assert_allclose(t.data.reshape(-1) / 32, expected, rtol=1e-6)
    make(out / "im-4.gguf", 4, True)
    bad = subprocess.run(cmd, cwd=tmp, capture_output=True, check=False)
    assert bad.returncode and b"unexpected loop counts" in bad.stderr
