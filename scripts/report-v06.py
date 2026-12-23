"""Reject mixed trials and publish numeric measurements without machine-specific paths."""
import json
import hashlib
import runpy
from pathlib import Path
from statistics import median

root = Path(".local/v06")
out = Path("results/v06")
out.mkdir(exist_ok=True, parents=True)


def read(path):
    return json.loads(path.read_text(errors="replace"))


def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2) + "\n")


def timing(group, k, baseline=None):
    path, = (root / group).glob(f"*-k{k}-quick-*.json")
    run = read(path)
    cases = run["cases"]
    assert run["exit_code"] == 0 and run["placement"]
    assert run["loops"] == k and run["device"] == "htp"
    assert [c["warmup"] for c in cases] == [True, False, False]
    assert all(len(c["tokens"]) == 8 and c["timings"]["prompt_n"] == 32 for c in cases)
    if baseline:
        for field in ("input","model_sha256","conditioning","fastrpc","ggml_base","gdn_select"):
            assert run[field] == baseline[field], (field, path)
        assert [c["tokens"] for c in cases] == [c["tokens"] for c in baseline["cases"]], path
    rates = [round(c["timings"]["predicted_per_second"], 4) for c in cases[1:]]
    return run, dict(decode_tps=round(median(rates),3), trials=rates,
                     prompt_ms=median(c["timings"]["prompt_ms"] for c in cases[1:]),
                     wall_ms=median(c["wall_ms"] for c in cases[1:]),
                     tokens=cases[1]["tokens"], dsp=run["dsp"], host=run["host"], graph=run["graph_lib"])


bench = {}
for k in range(1,5):
    ref, base = timing("hmx", k)
    bench[k] = dict(control=base)
    for mode in ("mv", "pinned", "square"):
        run, record = timing(mode, k, ref)
        if mode == "pinned":
            trace = (root / mode / f"k{k}.log").read_text(errors="replace")
            record["table_uploads_including_startup"] = trace.count("Dory upload ")
        if mode == "square":
            assert run["square_patch"] == hashlib.sha256(Path("kernels/square.patch").read_bytes()).hexdigest()
        bench[k][mode] = record
    print(k, [r["decode_tps"] for r in bench[k].values()])
screens = {}
for mode in ("pinned","square"):
    screen, = (root / (mode+"-screen")).glob("*.json")
    cases = read(screen)["cases"]
    assert len(cases)==12
    screens[mode] = {c["id"]:c["answer"] for c in cases}
    assert all(c["correct"] for c in cases)
    print(mode, sum(c["correct"] for c in cases))
save("bench.json", bench)
trace = root / "square-profile/k4.log"
assert trace.read_text(errors="replace").count("profile-op MUL_MAT+REGLU|") == 53*21
profile = runpy.run_path("scripts/profile-v05.py")["dsp"](trace)
assert "REGLU" not in profile["operators"]
save("fusion.json", dict(screen=screens, fused_decode_calls=53*21, profile=profile))

vtcm = {}
for mode in (3,4,5):
    base = Path(".local/v05")
    reduced = root / "vtcm"
    csv = f"op-{mode}.csv"
    assert (base/csv).read_bytes() == (reduced/csv).read_bytes()
    def kernels(folder):
        return [line.split('|')[5].split(' vtcm ') for line in (folder / f'op-{mode}.log').read_text(errors="replace").splitlines()
                if 'profile-op GATED_DELTA_NET' in line]
    before, after = kernels(base), kernels(reduced)
    assert len(before)==len(after)==59
    changes = {}
    for (tag, size), (new_tag, new_size) in zip(before, after):
        assert tag == new_tag
        if tag.startswith('hmx'):
            assert int(size)-int(new_size)==8192*int(tag.split()[-1])
        else:
            assert size == new_size
        changes[tag] = [int(size),int(new_size)]
    vtcm[mode] = dict(cases=len(before), same_error_report=True, bytes=changes)
save("vtcm.json", vtcm)
