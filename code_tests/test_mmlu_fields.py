import unittest
from tools.grading.tasks import grade


class MMLUFields(unittest.TestCase):
    def check_field(self, text, expected):
        for reference in ("A", "E", "J"):
            row = dict(task="mmlu_pro", verifier=dict(answer=reference))
            result = grade(row, "</think>" + text, "stop", None, None)
            self.assertEqual(result["prediction"], expected, text)
            self.assertEqual(result["status"] == "correct", expected == reference, text)
            self.assertEqual(result["policy"], "mmlu-pro-explicit-box-v3")

    def test_positive(self):
        for text, letter in [
            (r"\boxed{\text{Answer: J}}", "J"),
            (r"Answer: \boxed{\text{E)} 4.4\times 10^{-3}}", "E"),
            ("Answer: I (measurement of pressure)", "I"),
            ("Answer: D (a single option letter).", "D"),
            ("Answer: X (F)", "F"),
            ("Answer: A\nFinal answer: B", "B"),
            (r"\boxed{H)", "H"),
        ]:
            self.check_field(text, letter)

    def test_negative(self):
        for text in [
            "Answer: X",
            "Answer: X (a single option letter)",
            "Answer: A (B)",
            "Answer: A (B or C)",
            "Answer: C (or D)",
            r"\boxed{F} or \boxed{H}",
            r"\boxed{E, J}",
            "Answer: A/B",
            "Answer: a correct choice",
        ]:
            self.check_field(text, None)
