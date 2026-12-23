"""Check the supervisor with synthetic temperatures and short child processes."""

import runpy
import unittest
from unittest.mock import patch
from pathlib import Path

run = runpy.run_path(str(Path(__file__).with_name("cool-run.py")))["run"]


class ThermalTests(unittest.TestCase):
    def test_warm(self):
        with (
            patch.dict(run.__globals__, peak=lambda: 65),
            patch("time.monotonic", side_effect=[0, 31]),
            patch("subprocess.Popen") as child,
        ):
            with self.assertRaisesRegex(RuntimeError, "Too warm"):
                run(["true"])
            child.assert_not_called()

    def test_stop(self):
        readings = iter([45, 78])
        with patch.dict(run.__globals__, peak=lambda: next(readings)):
            with self.assertRaisesRegex(RuntimeError, "Thermal stop"):
                run(["sleep", "5"])

    def test_error(self):
        with patch.dict(run.__globals__, peak=lambda: 40):
            self.assertEqual(run(["false"]), 1)

    def test_no_sensor(self):
        with patch.object(Path, "glob", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "No temperature"):
                run(["true"])


unittest.main()
