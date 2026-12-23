"""Route a local conversation across lazy, persistent workers with fixed loop budgets."""

import argparse
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

from phase1 import server
from route import depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 2048:
        parser.error("tokens must be between 1 and 2048")
    device = "cpu" if args.cpu else "rect"
    fixed = None
    history = []
    workers = {}
    print("Use /auto, /1 through /4, /new or /quit. Each used depth stays resident.")
    with tempfile.TemporaryDirectory(dir=".local") as logs, ExitStack() as stack:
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
            if question == "/auto":
                fixed = None
                continue
            if question in ("/1", "/2", "/3", "/4"):
                fixed = int(question[1:])
                continue
            if not question:
                continue
            k = min(args.limit, fixed or depth(question))
            print(f"Dory ({k} loops) > ", end="", flush=True)
            if k not in workers:
                workers[k] = stack.enter_context(
                    server(
                        device,
                        k,
                        build=os.getenv("HTP_BUILD", "rect-eight-dma"),
                        log_dir=Path(logs),
                        max_tokens=args.tokens,
                    )
                )
            turns = history + [{"role": "user", "content": question}]
            choice = workers[k](turns)["choices"][0]
            text = choice["message"]["content"]
            print(text, "[truncated]" if choice["finish_reason"] == "length" else "")
            history = turns + [{"role": "assistant", "content": text}]


if __name__ == "__main__":
    main()
