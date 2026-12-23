"""Synthetic profile records for the trace verifier. No DSP is needed."""
import subprocess
import sys
import tempfile
from pathlib import Path

script = Path(__file__).with_name("report-prefill.py")
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for suite, lengths in (
        ("prefill", [6, 15, 18, 30, 33, 48, 51, 96, 192, 3, 16, 17, 32]),
        ("decode", [3] * 24 + [1, 2, 4, 6, 3, 3, 3, 6, 3, 3, 6]),
    ):
        for build in ("rect-decode", "rect-prefill"):
            prefix = root / f"{build}-{suite}"
            csv = ["tokens,max_output_error,max_state_error"]
            trace = []
            for i, n in enumerate(lengths):
                csv.append(f"{n},0,0")
                trace.append("profile-op GATED_DELTA_NET+CPY|usec 20 cycles 40000 start 4294967290")
                if build == "rect-decode" or n <= 3 or n % 3 or (suite == "decode" and i == 27):
                    continue
                for t in range((n+15)//16):
                    for h in range(96):
                        for action in ("start", "stop"):
                            trace.append(f"HVX_GDN_PREP: thread {h%8} info {512+h} {action} {t+1}")
            prefix.with_suffix(".csv").write_text("\n".join(csv))
            prefix.with_suffix(".log").write_text("\n".join(trace))
    cmd = [sys.executable, str(script), tmp]
    subprocess.run(cmd, capture_output=True, check=True)
    path = root / "rect-prefill-prefill.log"
    path.write_text(path.read_text().replace("info 512 start", "info 513 start", 1))
    bad = subprocess.run(cmd, capture_output=True)
    if bad.returncode == 0 or b"ValueError" not in bad.stderr:
        raise AssertionError("incorrect head tags accepted")
