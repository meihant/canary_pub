import unittest

from tools.grading.tasks import grade


class MMLUFields(unittest.TestCase):
    def check_field(self, text, expected):
        for reference in ("A", "E", "J"):
            row = {"task": "mmlu_pro", "verifier": {"answer": reference}}
            result = grade(row, "</think>" + text, "stop", None, None)
            self.assertEqual(result["prediction"], expected, text)
            self.assertEqual(result["status"] == "correct", expected == reference, text)
            self.assertEqual(result["policy"], "mmlu-pro-explicit-choice-v4")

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

    def test_repeated_and_placeholder_fields(self):
        for text, choice in [
            ("Answer: D (d) description", "D"),
            ("Answer: H (Cor pulmonale)", "H"),
            (r"\boxed{D} \quad 0.06 volts", "D"),
            ("Answer: X (a single option letter).  \n**I**", "I"),
            ("Answer: X\n\nE) 1.5", "E"),
            ("Answer: X C", "C"),
            (r"\boxed{X} \quad (Option D)", "D"),
            ("Answer: (H)\nExplanation follows.", "H"),
            ("Answer: G (a single letter)\n\nReasoning: ...", "G"),
            ("Correct option: (J)", "J"),
            (r"\boxed{2.2} so \boxed{H}", "H"),
            (r"\boxed{I}" + "\nFinal Answer: E", "E"),
            (r"\boxed{H}" + "\n" + r"\boxed{H}", "H"),
            (r"Answer: E (e)" + "\n" + r"\boxed{E}", "E"),
        ]:
            self.check_field(text, choice)

    def test_conflicts_and_empty_corrections(self):
        for text in [
            r"\boxed{D}" + "\nFinal Answer:",
            r"\boxed{D}" + "\nFinal answer: X",
            r"\boxed{D}" + "\nFinal answer: E / I",
            r"\boxed{D}" + "\n" + r"\boxed{A}",
            r"Answer: I \boxed{A}",
            "Answer: X (a single option letter)\nA) first\nB) second",
            "Answer: E\nF",
            "Answer: (D)\nor (I)",
            "Answer: E or Answer: I",
            "Answer: A. B.",
            r"\boxed{Answer: A} or \boxed{Answer: C}",
            "Answer: X (a single option letter)\nF or H",
            "Answer: D (g) text",
            "Answer: (G) and (B)",
            "Answer: B (b) or (C)",
            r"\boxed{C_{10}H_{14}N_2}",
            "Answer: X\nA possible answer",
            "Answer: X (a single option letter).",
        ]:
            self.check_field(text, None)

    def test_only_labels_in_this_question(self):
        row = {
            "task": "mmlu_pro",
            "question": "J) stem",
            "problem": "J) stem\nA) a\nB) b\nC) c",
            "verifier": {"answer": "C"},
        }
        result = grade(row, "</think>Answer: J", "stop", None, None)
        self.assertIsNone(result["prediction"])
        self.assertEqual(result["invalid_option"], "J")
        self.assertEqual(result["status"], "incorrect")
        for text in ["Answer: C", "Answer: C</think>", "</think>Answer: X"]:
            result = grade(row, text, "length", None, None)
            self.assertIsNone(result["prediction"])
            self.assertEqual(result["status"], "incorrect")
