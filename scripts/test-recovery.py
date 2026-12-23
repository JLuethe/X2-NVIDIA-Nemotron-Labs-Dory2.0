import io
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from phase1 import read_stream
from recover import Workers


class Recovery(unittest.TestCase):
    def exercise(self, failure):
        events = []
        turns = [{"role": "user", "content": "hello"}]

        @contextmanager
        def mock(device, k, **kwargs):
            events.append((device, kwargs["low_memory"]))
            self.assertEqual(k, 3)
            if device == "rect":
                (kwargs["log_dir"] / "rect-3.log").write_text(failure)
                raise RuntimeError("startup")
            yield lambda t: {"choices": [t]}

        with tempfile.TemporaryDirectory() as logs, patch("recover.server", mock), Workers(logs) as w:
            self.assertIs(w.request(3, turns), turns)
            self.assertIs(w.request(3, turns), turns)
        return events

    def test_session(self):
        self.assertEqual(self.exercise("failed to open session"), [("rect", False), ("cpu", False)])

    def test_stale_fd(self):
        for msg in ["FastRPC stale map", "buffer mapping failed fd 38 error 0x0000001a"]:
            self.assertEqual(self.exercise(msg), [("rect",False),("rect",False),("cpu",False)])

    def test_cpu_opt_out(self):
        with Workers(".",cpu=True) as worker:
            self.assertFalse(worker.retry_npu())
            self.assertEqual(worker.device,"cpu")

    def test_cooldown(self):
        events = []
        @contextmanager
        def mock(device, k, **kwargs):
            events.append(device)
            if len(events)==1:
                (kwargs["log_dir"]/"rect-1.log").write_text("ENOSPC")
                raise RuntimeError("startup")
            yield lambda turns: {"choices":[turns]}
        with tempfile.TemporaryDirectory() as logs, patch("recover.server",mock), Workers(logs) as w:
            with patch("recover.time.monotonic",return_value=0):
                w.request(1,[])
                w.request(1,[])
                self.assertEqual(events,["rect","cpu"])
            with patch("recover.time.monotonic",return_value=60):
                self.assertEqual(w.request(1,["history"]),["history"])
                self.assertEqual(events,["rect","cpu","rect"])

    def test_mapping(self):
        self.assertEqual(self.exercise("fastrpc_mmap failed"),
                         [("rect", False), ("rect", True), ("cpu", False)])

    def test_allocation(self):
        self.assertEqual(self.exercise("rpcmem_alloc failed"),
                         [("rect", False), ("rect", True), ("cpu", False)])

    def test_reconnect(self):
        events = []

        @contextmanager
        def mock(device, k, **kwargs):
            events.append(device)
            def answer(turns):
                if device == "rect" and turns == ["second"]:
                    raise ConnectionError()
                return {"choices": [turns]}
            self.assertTrue(kwargs["check_health"])
            yield answer

        with tempfile.TemporaryDirectory() as logs, patch("recover.server", mock), Workers(logs) as w:
            w.request(1, ["first"])
            w.request(1, ["first"])
            self.assertEqual(events, ["rect"])
            self.assertEqual(w.request(1, ["second"]), ["second"])
        self.assertEqual(events, ["rect", "rect", "cpu"])

    def test_hybrid_survives(self):
        events = []

        @contextmanager
        def mock(device, k, **kwargs):
            events.append((device, kwargs["low_memory"]))
            if not kwargs["low_memory"]:
                (kwargs["log_dir"] / "rect-1.log").write_text("fastrpc_mmap failed")
                raise RuntimeError()
            yield lambda t: {"choices": [t]}

        with tempfile.TemporaryDirectory() as logs, patch("recover.server", mock), Workers(logs) as w:
            for i in range(2):
                self.assertEqual(w.request(1, [i]), [i])
        self.assertEqual(events, [("rect", False), ("rect", True)])

    def test_interrupted_reply(self):
        with redirect_stdout(io.StringIO()), self.assertRaises(ConnectionError):
            read_stream([b'data: {"choices":[{"delta":{"content":"partial"}}]}'])

    def test_release_before_replay(self):
        events = []

        @contextmanager
        def mock(device, k, **kwargs):
            def answer(turns):
                if device == "rect" and k == 2:
                    raise ConnectionError()
                return {"choices": [turns]}
            events.append(device)
            try:
                yield answer
            finally:
                events.append(f"closed {k}")

        with tempfile.TemporaryDirectory() as logs, patch("recover.server", mock), Workers(logs) as w:
            w.request(1, [])
            self.assertEqual(w.request(2, ["history"]), ["history"])
        self.assertEqual(events, ["rect", "closed 1", "rect", "closed 2", "cpu", "closed 2"])


if __name__ == "__main__":
    unittest.main()
