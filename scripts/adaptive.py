"""Route a local conversation across lazy, persistent workers with fixed loop budgets."""

import argparse
import signal
import sys
import tempfile

from recover import Workers
from route import depth


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--policy", choices=("fast", "balanced", "quality"), default="balanced")
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 2048:
        parser.error("tokens must be between 1 and 2048")
    fixed = None
    history = []
    print("Use /auto, /1 through /4, /fast, /balanced, /quality, /new or /quit. One worker stays resident. Use /npu to retry acceleration.")
    with tempfile.TemporaryDirectory(dir=".local") as logs, Workers(logs, cpu=args.cpu, tokens=args.tokens) as workers:
        while True:
            try:
                question = input("You > ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if question == "/quit":
                break
            if question == "/new":
                history.clear()
                continue
            if question in ("/fast", "/balanced", "/quality"):
                args.policy = question[1:]
                fixed = None
                continue
            if question == "/auto":
                fixed = None
                continue
            if question in ("/1", "/2", "/3", "/4"):
                fixed = int(question[1:])
                continue
            if question == "/npu":
                print("Retrying NPU on the next turn." if workers.retry_npu() else "CPU-only mode.")
                continue
            if not question:
                continue
            k = min(args.limit, fixed or depth(question, args.policy))
            print(f"Dory ({k} loops) > ", end="", flush=True)
            turns = history + [{"role": "user", "content": question}]
            choice = workers.request(k, turns)
            text = choice["message"]["content"]
            print(text, "[truncated]" if choice["finish_reason"] == "length" else "")
            history = turns + [{"role": "assistant", "content": text}]


if __name__ == "__main__":
    main()
