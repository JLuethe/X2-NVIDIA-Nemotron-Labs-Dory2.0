"""Run private loopback servers and record the new development checks."""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

os.chdir(Path(__file__).resolve().parents[1])
OUT = Path(".local/phase1")
OUT.mkdir(exist_ok=True, parents=True)
CASES = [
    ("subtract", "Subtract 37 from 85. Return only the number.", "48"),
    (
        "python",
        'What does Python print for print(len("otter"))? Output just the number.',
        "5",
    ),
    (
        "lookup",
        "Ava has a red kite. Kai has a green kite. Who has the green kite? Reply with the name only.",
        "Kai",
    ),
    ("copy", "Return only the last three characters of AC-174.", "174"),
]


def read_stream(response):
    parts = []
    reason = None
    for line in response:
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            if reason is None:
                break
            print()
            return {"choices": [{"message": {"content": "".join(parts)}, "finish_reason": reason}]}
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError("generation failed")
        if not chunk["choices"]:
            continue
        choice = chunk["choices"][0]
        text = choice["delta"].get("content") or ""
        print(text, end="", flush=True)
        parts.append(text)
        reason = choice.get("finish_reason") or reason
    raise ConnectionError("incomplete response")


@contextmanager
def server(device, k, *, log_dir=OUT, build=None, logprobs=False, max_tokens=24,
           low_memory=False, stream=False, threads="4", verbose=False, check_health=False):
    if device not in {"cpu", "rect", "fast", "bf16"} or k not in range(1, 5):
        raise ValueError("invalid backend or loop count")
    log_dir.mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = dict(
        os.environ,
        HTP_BUILD=build or ("fast" if device == "fast" else "rect"),
        THREADS=threads,
        DORY_API_KEY=secrets.token_hex(24),
    )
    if verbose:
        env["DORY_VERBOSE"] = "1"
    if device != "bf16":
        cmd = [
            sys.executable,
            "scripts/x2.py",
            "cpu" if device == "cpu" else "htp",
            "--loops",
            str(k),
            "--serve",
            port,
        ]
        if low_memory:
            cmd.append("--low-memory")
    else:
        env["LLAMA_API_KEY"] = env["DORY_API_KEY"]
        cmd = [
            ".local/build/bin/llama-server",
            "-m",
            ".local/dory-bf16.gguf",
            "--alias",
            "dory",
            "--host",
            "127.0.0.1",
            "--port",
            port,
            "-t",
            "12",
            "-tb",
            "12",
            "-np",
            "1",
            "-c",
            "4096",
            "--reasoning",
            "off",
            "--jinja",
            "--no-cache-prompt",
            "--cache-ram",
            "0",
            "--no-context-shift",
            "--override-kv",
            f"dory2.num_loops=int:{k},dory2.recurrent_kv_cache_mode=str:per_loop",
        ]

    def call(path, messages=None):
        payload = (
            None
            if messages is None
            else json.dumps(
                {
                    "model": "dory",
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "cache_prompt": False,
                    "seed": 42,
                    "stream": stream,
                    **({"logprobs": True, "top_logprobs": 5} if logprobs else {}),
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            ).encode()
        )
        req = Request(
            "http://127.0.0.1:" + port + path,
            payload,
            {
                "Authorization": "Bearer " + env["DORY_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        with urlopen(req, timeout=3 if messages is None else 180) as response:
            if stream and messages is not None:
                return read_stream(response)
            return json.load(response)

    with (log_dir / f"{device}-{k}.log").open("w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 90
            while True:
                if p.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"check {log.name}")
                try:
                    if call("/health")["status"] == "ok":
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.25)
            def infer(turns):
                if check_health and (p.poll() is not None or call("/health").get("status") != "ok"):
                    raise ConnectionError("unhealthy worker")
                return call("/v1/chat/completions", turns)

            yield infer
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def ask(infer, prompt, history=()):
    turns = list(history) + [{"role": "user", "content": prompt}]
    answer = infer(turns)["choices"][0]
    if answer["finish_reason"] != "stop":
        raise ValueError("incomplete response")
    text = answer["message"]["content"].strip()
    return text, turns + [{"role": "assistant", "content": text}]


def compare(device):
    for k in range(1, 5):
        rows = []
        with server(device, k) as infer:
            for name, prompt, target in CASES:
                text, _ = ask(infer, prompt)
                rows.append(
                    {"case": name, "prompt": prompt, "target": target, "answer": text}
                )
                print(device, k, name, text, flush=True)
            if device == "rect":
                for word in ("plum", "mint"):
                    first, history = ask(
                        infer, f"Remember the code word {word}. Reply only OK."
                    )
                    second, _ = ask(
                        infer,
                        "What was the code word? Reply with that word only.",
                        history,
                    )
                    rows.append(
                        {
                            "case": "history",
                            "target": word,
                            "first": first,
                            "answer": second,
                        }
                    )
                reset, _ = ask(
                    infer,
                    "If I previously gave you a code word in this conversation return it. Otherwise reply only NONE.",
                )
                rows.append({"case": "reset", "target": "NONE", "answer": reset})
        (OUT / f"{device}-{k}.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["bf16", "rect", "fast"])
    compare(parser.parse_args().device)
