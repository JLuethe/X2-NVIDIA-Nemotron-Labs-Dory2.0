"""Bounded recovery for interactive use only. Benchmarks remain strict."""
import os
import sys
import time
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
        self.cpu_only = cpu
        self.initial_partial = low_memory
        self.retry_at = None

    def close(self):
        try:
            super().close()
        finally:
            self.workers.clear()

    def retry_npu(self):
        """Discard this worker and try the configured offload on the next turn."""
        if self.cpu_only:
            return False
        self.close()
        self.device = "rect"
        self.partial = self.initial_partial
        self.retry_at = None
        return True

    def request(self, k, turns):
        if self.retry_at is not None and time.monotonic() >= self.retry_at:
            self.retry_npu()
        # Each loop count owns a complete model and a separate DSP session.
        # Keep one live at a time. Callers replay the full conversation.
        if self.workers and k not in self.workers:
            self.close()
        retried = False
        while True:
            try:
                reused = k in self.workers
                if not reused:
                    self.workers[k] = self.enter_context(server(
                        self.device, k, log_dir=self.logs,
                        build=os.getenv("HTP_BUILD", "rect-eight-dma"),
                        check_health=True, max_tokens=self.tokens, low_memory=self.partial,
                        stream=self.stream, threads=os.getenv("THREADS", "4"),
                    ))
                return self.workers[k](turns)["choices"][0]
            except (RuntimeError, OSError, HTTPException) as error:
                if isinstance(error, HTTPError) and error.code < 500:
                    raise
                if self.device == "cpu":
                    raise
                self.close()
                path = self.logs / f"rect-{k}.log"
                log = b""
                if path.exists():
                    with path.open("rb") as f:
                        f.seek(max(0, path.stat().st_size - 8192))
                        log = f.read().lower()
                mapping = any(x in log for x in (b"fastrpc_mmap", b"rpcmem_alloc failed",
                                                   b"failed to allocate", b"map buffer"))
                session = any(x in log for x in (b"open session", b"enospc", b"no space left"))
                stale = b"fastrpc stale map" in log or (
                    b"buffer mapping failed" in log and b"error 0x0000001a" in log)
                if stale and not session and not retried:
                    target = "a fresh Hexagon worker"
                elif not session and not retried and mapping and not self.partial:
                    self.partial = True
                    self.retry_at = time.monotonic() + 60
                    target = "partial offload"
                elif not session and not retried and reused and not mapping:
                    target = "a fresh Hexagon worker"
                else:
                    self.device = "cpu"
                    self.partial = False
                    self.retry_at = time.monotonic() + 60
                    target = "CPU"
                retried = True
                print(f"\nHexagon failed. Discard any partial reply. Retrying with {target}.",
                      file=sys.stderr, flush=True)
