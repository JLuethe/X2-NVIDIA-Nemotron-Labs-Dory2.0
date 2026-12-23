import runpy
import unittest
from pathlib import Path
from unittest.mock import Mock, call

restart = runpy.run_path(str(Path(__file__).with_name("cdsp-recovery.py")))["restart"]


class Reset(unittest.TestCase):
    def test_idle(self):
        state, ready = Mock(), Mock()
        state.read_text.return_value = "running\n"
        restart(state, set, ready)
        self.assertEqual(state.write_text.call_args_list,[call("stop"),call("start")])
        ready.assert_called_once_with(state)

    def test_busy(self):
        state = Mock()
        state.read_text.return_value = "running"
        with self.assertRaises(RuntimeError):
            restart(state,lambda:{123})
        state.write_text.assert_not_called()

    def test_offline(self):
        state = Mock()
        state.read_text.return_value = "offline"
        with self.assertRaises(RuntimeError):
            restart(state,set)
        state.write_text.assert_not_called()

    def test_stop_denied(self):
        state = Mock()
        state.read_text.return_value = "running"
        state.write_text.side_effect = PermissionError()
        with self.assertRaises(PermissionError):
            restart(state,set)
        state.write_text.assert_called_once_with("stop")


if __name__=="__main__":
    unittest.main()
