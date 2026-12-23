import unittest
from route import depth


class Routing(unittest.TestCase):
    def test_budgets(self):
        for prompt, expected in [
            ("Copy these letters exactly", 1),
            ("Python print('example'[:2])", 2),
            ("What is 3 * 7 + 4? Reply only with a number", 3),
            ("Explain how a battery works.", 3),
            ("A came after B and before C. Reply only with the middle name", 3),
            ("Python: for item in values: print(item)", 4),
            ("Debug this output", 4),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(depth(prompt), expected)
                self.assertEqual(depth(prompt, "fast"), max(1, expected-1))
                self.assertEqual(depth(prompt, "quality"), min(4, expected+1))


if __name__ == "__main__":
    unittest.main()
