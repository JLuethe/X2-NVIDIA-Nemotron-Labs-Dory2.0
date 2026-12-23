"""Count actual DSP operations for the two-loop, two-question probe."""
from collections import Counter
import json
import os
from pathlib import Path
import re

log = Path('.local/htp-k2-2.log').read_text(errors='replace')
counts = Counter(re.findall(r'HTP0 profile-op ([^|\n]+)\|', log))
if not counts['MUL_MAT'] or 'Hexagon Arch version v81' not in log:
    raise SystemExit('Run GGML_HEXAGON_PROFILE=1 THREADS=4 python3 scripts/x2.py htp --loops 2 --count 2')
result = json.loads((Path(os.getenv('DORY_RESULTS', '.local/results/x2')) / 'htp-k2-2.json').read_text())
report = {'scope': 'Entire server session including warm-up. Counts of profile records, not latency shares.',
          'dsp_sha256': result['dsp'], 'record_counts': dict(counts.most_common())}
print(json.dumps(report, indent=2))
