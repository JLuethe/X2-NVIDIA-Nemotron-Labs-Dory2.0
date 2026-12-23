"""Bounded recovery for interactive use only. Benchmarks remain strict."""
import os
import sys
from contextlib import ExitStack
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError

from phase1 import server


class Workers(ExitStack):
    def __init__(self, logs, *, cpu=False, low_memory=False, stream=False, tokens=512):
        super().__init__()
        self.logs = Path(logs)
        self.device = "cpu" if cpu else "rect"
        self.partial = low_memory
        self.stream = stream
        self.tokens = tokens
        self.workers = {}

    def request(self, k, turns):
        while True:
            try:
                if k not in self.workers:
                    self.workers[k] = self.enter_context(server(
                        self.device, k, log_dir=self.logs,
                        build=os.getenv("HTP_BUILD", "rect-eight-dma"),
                        max_tokens=self.tokens, low_memory=self.partial,
                        stream=self.stream, threads=os.getenv("THREADS", "4"),
                    ))
                return self.workers[k](turns)["choices"][0]
            except (RuntimeError, OSError, HTTPException) as error:
                if isinstance(error, HTTPError) and error.code < 500:
                    raise
                if self.device == "cpu":
                    raise
                self.close()
                self.workers.clear()
                path = self.logs / f"rect-{k}.log"
                log = b""
                if path.exists():
                    with path.open("rb") as f:
                        f.seek(max(0, path.stat().st_size - 8192))
                        log = f.read().lower()
                mapping = any(x in log for x in (b"fastrpc_mmap", b"rpcmem_alloc failed",
                                                   b"failed to allocate", b"map buffer"))
                session = any(x in log for x in (b"open session", b"enospc", b"no space left"))
                self.partial = mapping and not session and not self.partial
                if not self.partial:
                    self.device = "cpu"
                target = "partial offload" if self.partial else "CPU"
                print(f"\nHexagon failed. Discard any partial reply. Retrying with {target}.",
                      file=sys.stderr, flush=True)
