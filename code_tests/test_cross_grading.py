"""Final-response checks for the balanced20 cross-task benchmarks."""

import unittest
from unittest.mock import patch

from tools.grading.tasks import grade


def evaluate(task, text, answer, category=None):
    row = dict(task=task, category=category, verifier={"answer": answer})
    return grade(row, text, "stop", None, None)


class CrossGrading(unittest.TestCase):
    def test_gpqa(self):
        for s in [
            "Answer: (B)",
            r"Answer: $\boxed{\text{B}}$",
            "Answer: B) detail",
            "Answer: A\nAnswer: B",
        ]:
            self.assertEqual(evaluate("gpqa", "</think>" + s, "B")["status"], "correct")
        for s in [
            "Answer: A, B, C, or D.",
            "Answer: (A) or (B)",
            "Answer: E",
            "Answer: a valid result",
            "B and A",
        ]:
            self.assertIsNone(evaluate("gpqa", "</think>" + s, "A")["prediction"])

    def test_mmlu_explicit(self):
        for s in [
            "Answer: (J)",
            r"Answer: $\boxed{\text{J}}$",
            "**Answer:** J",
            "Answer: X (J)",
            "Answer: a\nFinal answer is J",
            r"\boxed{J}",
            "Answer: J) option text",
            "Answer: option J",
        ]:
            with self.subTest(s=s):
                a = evaluate("mmlu_pro", "</think>" + s, "J")
                self.assertEqual(a["status"], "correct")

    def test_ambiguous(self):
        for s in [
            "A or B",
            "A and B",
            "(A) / (D)",
            "(A), (B)",
            "A, B",
            "A is possible",
            "a possible result",
            "B\nAnswer:",
            "X",
            r"\boxed{A} or \boxed{B}",
            "A (B)",
            "A/B",
            "K",
        ]:
            with self.subTest(s=s):
                a = evaluate("mmlu_pro", "</think>Answer: " + s, "A")
                self.assertIsNone(a["prediction"])
                self.assertEqual(a["status"], "incorrect")

    def test_no_gold_inference(self):
        for answer in ["A", "C", "H"]:
            a = evaluate("mmlu_pro", "Answer: H</think>Answer: B", answer)
            self.assertEqual(a["prediction"], "B")
            self.assertEqual(a["status"], "incorrect")
            self.assertIsNone(evaluate("mmlu_pro", "Answer: H", answer)["prediction"])

    def test_bbh(self):
        for category, s, gold in [
            ("date_understanding", "Answer:. (D) option text", "(D)"),
            ("reasoning_about_colored_objects", r"Answer: \boxed{\text{Q}}", "(Q)"),
            ("boolean_expressions", "Answer: True.", "true"),
            ("formal_fallacies", "- invalid", "invalid"),
            ("multistep_arithmetic_two", r"Answer: $\boxed{-12}$", "-12"),
            ("dyck_languages", r"Answer: \boxed{]\}>}", "] } >"),
            ("dyck_languages", "Answer: ))]}", ") ) ] }"),
            ("word_sorting", "Answer: brand, drum, red", "brand drum red"),
            ("movie_recommendation", "Answer: Title, Part II", "Title, Part II"),
        ]:
            with self.subTest(category=category):
                self.assertEqual(
                    evaluate("bbh", "</think>" + s, gold, category)["status"], "correct"
                )
                self.assertEqual(
                    evaluate("bbh", "</think>" + s, "wrong", category)["status"],
                    "incorrect",
                )

    def test_bbh_negatives(self):
        for category, s, gold in [
            ("date_understanding", "(C) or (B)", "(C)"),
            ("boolean_expressions", "True or False", "True"),
            ("object_counting", "4 or 5", "4"),
            ("word_sorting", "b a", "a b"),
            ("dyck_languages", "] )", ") ]"),
            ("dyck_languages", "[ ] )", "] )"),
        ]:
            self.assertEqual(
                evaluate("bbh", "</think>Answer: " + s, gold, category)["status"],
                "incorrect",
            )

    def test_lcb_last_complete_block(self):
        from tools.grading import code

        row = {"task": "livecodebench", "verifier": {}}
        first = "~~~python\nprint(1)\n~~~".replace("~~~", chr(96) * 3)
        second = first.replace("print(1)", "print(2)")
        with patch.object(code, "solution", return_value=None) as extract:
            grade(row, "</think>" + first + "\n" + second, "stop", None, None)
            self.assertEqual(extract.call_args.args[0], "print(2)")
            extract.reset_mock()
            grade(row, "</think>" + first + "\n" + second[:-3], "length", None, None)
            extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
