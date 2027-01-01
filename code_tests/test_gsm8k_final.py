import unittest
from tools.grading.gsm8k import grade


class ExplicitAnswerTests(unittest.TestCase):
    def score(self, text, gold="42", finish="stop"):
        return grade(text, "#### " + gold, finish)

    def test_layout(self):
        for token in ["#### 2. Add the totals", "#### **3. Multiply:**", "#### Step 1: Calculate"]:
            x = self.score("</think>\n" + token + "\n" + r"\boxed{42}")
            self.assertEqual(x["status"], "correct")
        self.assertEqual(self.score(r"</think>\boxed{\$1,\!234}", "1234")["status"], "correct")

    def test_explicit_terminal_field(self):
        for text in ["<think>Done. #### 42.", "### Final Answer: #### 42",
                     "Answer follows\n####\n42", "</think>The total is <answer>42</answer>.",
                     "<think>work\n#### 42.", "</think>\n#### <answer>\n42\n</answer>",
                     "#### 42.", "reasoning\n#### <answer>42</answer> kg.",
                     "</think>Cost is $\\boxed{6}$ per item.\n#### 42"]:
            self.assertEqual(self.score(text)["status"], "correct")
            self.assertEqual(self.score(text,"43")["status"], "incorrect")
        self.assertEqual(self.score("</think>We have <<6*7=42>>42 units.")["status"], "correct")

    def test_no_guessing(self):
        for text in ["<think>working 42", "<think>nested<think>\n#### 42", "", "Reasoning 42", "#### Step 42: stuff",
                     "#### 42 or 43", "#### 42. Add costs", "#### 41\n#### 42",
                     "</think>\\boxed{41}\n#### 42", "</think>Final answer: 41\n#### 42",
                     "#### 42\nmore text", "</think>", "#### 42 + 5"]:
            self.assertEqual(self.score(text)["status"], "unknown", text)

    def test_terminal_box_without_thinking_section(self):
        for text, gold in [
            ("Work: 6 * 7 = 42.\n" + r"Final Answer: The final answer is $\boxed{42}$", "42"),
            (r"Final Answer: $\boxed{70,000}$", "70000"),
            (r"Final Answer: \boxed{-9.25}.", "-37/4"),
            ("final answer: " + r"\boxed{0}" + "\n\n", "0"),
        ]:
            with self.subTest(text=text):
                result = self.score(text, gold)
                self.assertEqual(result["status"], "correct")
                self.assertEqual(result["extraction"], "terminal_box")
                self.assertEqual(result["prediction"], gold)
                wrong = self.score(text, "123")
                self.assertEqual(wrong["status"], "incorrect")
                self.assertEqual(wrong["prediction"], result["prediction"])

    def test_terminal_box_requires_a_unique_unambiguous_final_field(self):
        end = r"Final Answer: The final answer is $\boxed{42}$"
        for prefix in [
            "<think>still working", "<think><think>", "#### 41", "<answer>41</answer>",
            r"Earlier \boxed{41}", "Final Answer: 41", "The answer is 41.",
            "Answer: 41", "Final Answer: 42", "So the final answer is 41.",
        ]:
            text = prefix + "\n" + end
            self.assertEqual(self.score(text)["status"], "unknown", text)
        for text in [
            r"Calculation: \boxed{42}", r"\boxed{42}", r"Final Answer: \boxed{42 or 43}",
            r"Final Answer: \boxed{40+2}", r"Final Answer: $\boxed{42}",
            r"Final Answer: \boxed{42}$", r"Final Answer: $\boxed{42$",
            r"Final Answer: \boxed{4,2}", end + " or 43", end + "\nNot sure.",
        ]:
            self.assertEqual(self.score(text)["status"], "unknown", text)

    def test_terminal_box_preserves_existing_paths(self):
        from tools.grading.gsm8k import strict_grade

        end = r"Final Answer: $\boxed{42}$"
        self.assertEqual(strict_grade(end, "#### 42", "stop")["status"], "unknown")
        self.assertEqual(self.score(end, finish="length")["extraction"], "truncated_last_number")
        self.assertEqual(self.score(end, finish="abort")["status"], "unknown")
        self.assertEqual(self.score("#### 42")["extraction"], "terminal_hash")
        closed = self.score("</think>\n" + end)
        self.assertEqual(closed["status"], "correct")
        self.assertNotEqual(closed["extraction"], "terminal_box")
