"""Check X2 placement and global reference guard without opening the DSP."""
import unittest

from snapdragon import check_refs, placement


class ReloadTests(unittest.TestCase):
    def test_placement(self):
        for hybrid, count in [(False, 53), (True, 2)]:
            log = (f"offloaded {count}/53 layers to GPU\n"
                   "HTP0 model buffer size =  0.00 MiB\n"
                   "HTP0 model buffer size =  57.64 MiB")
            self.assertEqual(placement(log, hybrid)["offloaded"], count)
            with self.assertRaises(RuntimeError):
                placement(log, not hybrid)
            with self.assertRaises(RuntimeError):
                placement(log.replace("57.64", "0.00"), hybrid)
            with self.assertRaises(RuntimeError):
                placement(log.replace("offloaded", "requested"), hybrid)

    def test_refs(self):
        check_refs(27, 27)
        check_refs(28, 27)
        for start, end in [(27, 30), (None, 27), (27, None)]:
            with self.assertRaises(RuntimeError):
                check_refs(start, end)


if __name__ == "__main__":
    unittest.main()
