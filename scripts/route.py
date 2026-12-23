"""Choose an available warm backend and fixed loop budget before a request."""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def depth(prompt, policy="balanced"):
    """Choose before prefill. Formatting constraints do not imply easy reasoning."""
    if policy not in ("fast", "balanced", "quality"):
        raise ValueError("invalid routing policy")
    base = complexity(prompt)
    if policy == "fast":
        return max(1, base - 1)
    if policy == "quality":
        return min(4, base + 1)
    return base


def complexity(prompt):
    words = prompt.lower()
    if re.search(r"\b(for|while)\b[^\n]*:|\b(recursive|induction|counterexample|traceback)\b", words):
        return 4
    if (len(re.findall(r"\b(before|after|earlier|later|greater|less)\b", words)) >= 2
            or len(re.findall(r"\d+\s*[-+*/×÷]", words)) >= 2
            or re.search(r"\b(how many|how much|remaining|total|probability)\b", words)):
        return 3
    if len(prompt.split()) > 250:
        return 3
    if re.search(
        r"\b(prove|proof|derive|debug|repair|optimize)\b", prompt, re.IGNORECASE
    ):
        return 4
    if re.search(r"\b(compare|explain|why|analyze)\b", prompt, re.IGNORECASE):
        return 3
    if re.search(
        r"\b(code|python|function|sql|print|algorithm)\b|\w+\[.+\]",
        prompt,
        re.IGNORECASE,
    ):
        return 2
    if re.search(
        r"\b(copy|uppercase|lowercase|return only|sort|reply only)\b",
        prompt,
        re.IGNORECASE,
    ):
        return 1
    return 2


@lru_cache
def observations(device, k):
    if device not in ("cpu", "rect") or k not in range(1, 5):
        raise ValueError("device or depth")
    short = f"x2/cpu-k{k}-12.json" if device == "cpu" else f"rect/rect-htp-k{k}-12.json"
    long = (
        f"speed/cpu-k{k}-bench.json"
        if device == "cpu"
        else f"rect/rect-htp-k{k}-bench.json"
    )

    def load(path):
        return json.loads((ROOT / "results" / path).read_text())["cases"]

    return load(short), load(long) if k <= 2 else []


def select(prompt, input_tokens, output_tokens, available=("cpu", "rect"), limit=4):
    if (
        min(input_tokens, output_tokens) < 1
        or input_tokens + output_tokens > 4096
        or limit not in range(1, 5)
    ):
        raise ValueError("invalid request budget")
    k = min(depth(prompt), limit)

    def cost(device):
        short, long = observations(device, k)
        rows = long if long and (input_tokens >= 80 or output_tokens >= 12) else short

        def rate(field):
            return median(r["timings"][field] for r in rows if not r.get("warmup"))

        return input_tokens * rate("prompt_per_token_ms") + max(
            0, output_tokens - 1
        ) * rate("predicted_per_token_ms")

    estimates = {device: round(cost(device), 2) for device in available}
    return {
        "loops": k,
        "backend": min(estimates, key=estimates.get),
        "estimated_ms": estimates,
    }


def replay():
    prompts = json.loads((ROOT / "scripts/prompts.json").read_text())
    report = {}
    for device in ("cpu", "rect"):
        for k in range(1, 5):
            rows = observations(device, k)[0]
            assert [r["id"] for r in rows] == [p[0] for p in prompts]
            solved = sum(r["correct"] for r in rows)
            total = sum(r["seconds"] for r in rows)
            report[f"{device}-{k}"] = {
                "solved": solved,
                "seconds": round(total, 4),
                "seconds_per_correct": round(total / solved, 4) if solved else None,
            }
    routed = []
    for i, (label, prompt, _) in enumerate(prompts):
        route = select(prompt, 32, 4)
        row = observations(route["backend"], route["loops"])[0][i]
        routed.append(
            {"id": label, **route, "correct": row["correct"], "seconds": row["seconds"]}
        )
    return {"fixed": report, "routed": routed}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?")
    p.add_argument("--input", type=int, default=32)
    p.add_argument("--output", type=int, default=4)
    p.add_argument(
        "--available", nargs="+", choices=["cpu", "rect"], default=["cpu", "rect"]
    )
    p.add_argument("--limit", type=int, default=4)
    args = p.parse_args()
    print(
        json.dumps(
            select(args.prompt, args.input, args.output, args.available, args.limit)
            if args.prompt
            else replay(),
            indent=2,
        )
    )
