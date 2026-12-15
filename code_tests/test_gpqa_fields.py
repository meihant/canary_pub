import unittest

from tools.grading.tasks import extract_answer


class GpqaFields(unittest.TestCase):
    def test_math_choices(self):
        for letter, field in [
            ("B", r"\boxed{\text{Answer: B}}"),
            ("B", r"\boxed{\text{Answer: } B}"),
            ("D", r"\boxed{D} \quad \text{(10E, 15E, 18E)}"),
            ("C", r"\boxed{\text{C)} -\dfrac{12\hbar}{25}}"),
            ("A", r"\boxed{\text{A)} ~10^{-19} \, \text{J}}"),
            ("A", r"\boxed{A} \text{ 3}"),
            ("B", r"Answer: C. Final Answer: \boxed{\text{B}}"),
            ("C", r"\boxed{\text{C)}"),
            ("D", "Answer: A\nFinal Answer: D"),
            ("A", r"\boxed{D}" + "\nAnswer: A"),
        ]:
            with self.subTest(field=field):
                self.assertEqual(extract_answer(field), letter)

    def test_no_guessing(self):
        for field in [
            r"\boxed{A} or \boxed{B}",
            r"\boxed{\text{A}, \text{B}}",
            r"\boxed{A, B}",
            r"\boxed{A} and B",
            r"\boxed{A} / B",
            r"\boxed{A or B}",
            r"\boxed{B and C}",
            r"\boxed{B} or (C)",
            r"\boxed{a solution}",
            r"Answer: a choice",
            r"\boxed{B+C}",
            r"\boxed{A+B}",
            r"Answer: A, B, C, or D.",
            r"\boxed{F}",
        ]:
            with self.subTest(field=field):
                self.assertIsNone(extract_answer(field))
