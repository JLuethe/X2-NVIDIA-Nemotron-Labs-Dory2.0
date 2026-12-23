"""Validate post-reboot reloads, graph accounting and recovery tests."""
import json
from pathlib import Path

root = Path(".local/v08")
records = list(map(json.loads,(root/"cycles.jsonl").read_text().splitlines()))
assert len(records)==7
checks = []
for cycle, end in zip(records[1::2],records[2::2]):
    assert cycle["answer"]=="42"
    assert cycle["placement"]["offloaded"] == cycle["placement"]["total"] == 53
    after = end["after"]
    assert after["driver_refs"] == 0 and not after["cdsp_owners"]
    checks.append(dict(placement=cycle["placement"],answer=cycle["answer"],driver_refs=0,owners=0))

graphs = {}
for mode in ("dual","phases","fold"):
    folder=Path(".local/v07")/("account-"+mode)
    log=(folder/"k4.log").read_text(errors="replace")
    assert "does not match expectation" not in log
    lines=[line.split("~llama_context:",1)[1].strip() for line in log.splitlines()
           if "~llama_context:" in line and "matches expectation" in line]
    assert len(lines)==2
    def tokens(directory):
        path, = directory.glob("*-k4-quick-*.json")
        return [row["tokens"] for row in json.loads(path.read_text())["cases"]]
    measured=tokens(folder)
    assert len(measured)==3 and measured==tokens(folder.parent/"control")
    graphs[mode]=dict(checks=lines,matched_requests=len(measured))

failure = (root/"guard-test/run.log").read_text(errors="replace")
assert "rc=-991" in failure and "stale map requires fresh worker" in failure
recovered = (root/"reconnect.log").read_text()
assert "CPU 42 then NPU 43 with no new owners or references" in recovered
result = dict(cycles=checks,graphs=graphs,synthetic_unmap_rejected=True,
              injected_session_outage=dict(cpu="42",npu_follow_up="43"))
Path("results/v08/checks.json").write_text(json.dumps(result,indent=2)+"\n")
