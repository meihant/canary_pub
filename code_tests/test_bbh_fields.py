import unittest
from tools.grading.short import bbh_answer


class BBHFields(unittest.TestCase):
    def test_explicit(self):
        for category, text, pred in [
            ("web_of_lies", "Answer: Yes, Lee tells the truth.", "Yes"),
            ("sports_understanding", "Answer: ✅ No", "No"),
            ("choice", r"\boxed{D} \text{ (3pm to 9pm)}", "D"),
            (
                "dyck_languages",
                "Close the brackets.\n\n$$\n\\boxed{)}}]\u007d\n$$",
                ") } } ]",
            ),
            ("dyck_languages", "The answer is below.\n\\boxed{)}", ")"),
        ]:
            self.assertEqual(bbh_answer(text, category), pred, text)

    def test_negative(self):
        for category, text in [
            ("web_of_lies", "Answer: Yes, or no"),
            ("web_of_lies", "Answer: Yes, no"),
            ("web_of_lies", "Answer: Lee tells the truth."),
            ("web_of_lies", "Answer: Yes\nAnswer:."),
            ("choice", "Answer: A (B or C)"),
            ("choice", "Answer: A (B)"),
            ("choice", "Answer: D (or B)"),
            ("choice", "Answer: A or B"),
            ("dyck_languages", "\\boxed{)}\nAnswer:."),
        ]:
            self.assertIsNone(bbh_answer(text, category), text)
