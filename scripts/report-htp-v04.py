"""Tabulate short, paired X2 runs. Exclude the warmup and refuse mismatched trials."""
import json
from pathlib import Path
from statistics import median


def compare(root, names, prompt, count):
    signature = None
    rows = {}
    for name in names:
        data = json.loads((Path(root) / (name + ".json")).read_text())
        cases = data["cases"]
        if (data["exit_code"] or data["device"] != "htp" or not data["placement"]
                or len(data["input"]) != prompt or len(cases) != count + 1
                or [c["warmup"] for c in cases] != [True] + [False] * count):
            raise ValueError(name)
        tokens = [c["tokens"] for c in cases]
        if any(len(t) != (8 if prompt == 32 else 16) for t in tokens):
            raise ValueError(name)
        current = (data["model_sha256"], data["fastrpc"], data["loops"], data["input"], tokens)
        if signature is not None and current != signature:
            raise ValueError(f"mismatched model, runtime, depth, prompt or output for {name}")
        signature = current
        times = [c["timings"] for c in cases[1:]]
        rows[data["htp_build"]] = dict(
            dsp=data["dsp"], graph=data.get("graph_lib"),
            prompt_ms=median(t["prompt_ms"] for t in times),
            decode_tps=median(t["predicted_per_second"] for t in times),
            wall_ms=median(c["wall_ms"] for c in cases[1:]))
    return dict(model=signature[0], rpc=signature[1], loops=signature[2],
                prompt_tokens=prompt, measured_trials=count, builds=rows)


if __name__ == "__main__":
    results = []
    for k in range(1, 5):
        results.append(compare(".local/decode/bench", [
            f"rect-{b}-htp-k{k}-quick" for b in ("overlap", "decode")], 32, 2))
    results.append(compare(".local/v04/hardware", [
        "rect-prefill-htp-k1-quick", "rect-last-dma-htp-k1-quick-graph"], 32, 2))
    for n in (64, 128, 256, 512):
        results.append(compare(".local/v03/prefill", [
            f"rect-{b}-htp-k1-bench-p{n}" for b in ("eight-dma", "decode", "prefill")], n, 3))
    if len({(r["model"], r["rpc"]) for r in results}) != 1:
        raise ValueError("mixed builds")
    Path("results/v04/htp.json").write_text(json.dumps(results, indent=2) + "\n")
