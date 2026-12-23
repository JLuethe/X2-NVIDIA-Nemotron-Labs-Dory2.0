"""Check reference errors, tile counts and trace tags before benchmarking."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
for suite, count in (("prefill", 13), ("decode", 35)):
    reference = None
    for build in ("rect-decode", "rect-prefill"):
        prefix = root / f"{build}-{suite}"
        with prefix.with_suffix(".csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != count or any(
            not 0 <= float(row[key]) < 1e-4 for row in rows
            for key in ("max_output_error", "max_state_error")
        ):
            raise ValueError(prefix)
        if reference is not None and reference != rows:
            raise ValueError(f"reference errors differ for {prefix}")
        reference = rows
        ops = [op for op in prefix.with_suffix(".log").read_text(errors="replace")
               .split("profile-op ") if op.startswith("GATED_DELTA_NET")]
        if len(ops) != count:
            raise ValueError("missing profile records")
        for i, (row, op) in enumerate(zip(rows, ops)):
            cycles, start = map(int, re.search(r"cycles (\d+) start (\d+)", op).groups())
            n = int(row["tokens"])
            tiles = (n + 15) // 16 if build == "rect-prefill" and n > 3 and n % 3 == 0 else 0
            if suite == "decode" and i not in (31, 34):
                tiles = 0
            for action in ("start", "stop"):
                events = re.findall(r"HVX_GDN_PREP: thread \d+ info (\d+) " + action + r" (\d+)", op)
                tags = Counter(int(tag) for tag, stamp in events
                               if int(tag) >= 512 and (int(stamp) - start) % 2**32 < cycles)
                expected = Counter({512 + h: tiles for h in range(96)}) if tiles else Counter()
                if tags != expected:
                    raise ValueError((prefix, i, n, action, sum(tags.values()), tiles * 96))
        print(prefix, count, "passed")
