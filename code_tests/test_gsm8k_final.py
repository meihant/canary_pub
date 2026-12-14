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
