"""Regression tests for unambiguous final decisions and intact answer grids."""
import json
import pytest
from tools.grading.tasks import extract_answer, grade

REF = {"header": ["House", "Color"], "rows": [["1", "blue"], ["2", "green"]]}
GRID = {"House 1": {"Color": "Blue"}, "House 2": {"Color": [" green "]}}
FIELD = '"solution": ' + json.dumps(GRID)


def score(text, reason="stop"):
    return grade(dict(task="zebralogic", verifier=dict(solution=REF)), text, reason, None, None)


@pytest.mark.parametrize("output", [
    r"Final Answer: B) \boxed{D}",
    r"\boxed{A} \quad \boxed{C}",
    r"Answer: A or Answer: C",
    "Answer: C\nD",
    "Final answer: A, B",
    "Answer: B\nFinal answer: E",
    "Answer: B\nFinal answer:",
])
def test_conflicts(output):
    assert extract_answer(output) is None


@pytest.mark.parametrize("output", [
    r"Final choice: (B)", "Answer: A\nFinal answer: B",
    r"Correct option is \boxed{\text{B}}",
])
def test_decision(output):
    assert extract_answer(output) == "B"


@pytest.mark.parametrize("response", [
    "{" + FIELD + "}", '{"reasoning": "done"\n' + FIELD + '}',
    '{"reasoning": "done", ' + FIELD, '{"reasoning": "bad \\q", ' + FIELD + "}",
])
def test_complete_grid(response):
    result = score("scratch</think>" + response)
    assert result["status"] == "correct" and result["correct_cells"] == result["total_cells"] == 2


@pytest.mark.parametrize("response", [
    FIELD, "</think>" + FIELD[:-1], "</think>" + FIELD + "\n" + FIELD,
    '</think>{"solution": {"House 1":{"Color":"blue"}}}',
    '</think>{"solution": "not a grid"}',
    "</think>" + FIELD.replace('"Blue"', '["Blue", "red"]'),
    "</think>" + FIELD.replace('"Blue"', '"red","Color":"Blue"'),
    "</think>" + FIELD.replace('"House 2"', '"House 1"'),
    "</think>" + FIELD.replace('"Color"', '"Name"'),
    FIELD + "</think>no answer",
])
def test_no_grid_repair(response):
    assert score(response, "length")["status"] == "incorrect"


def test_no_recovery_from_truncated_second_grid():
    result = score("</think>{" + FIELD + "}\n{" + FIELD[:-2], "length")
    assert result["status"] == "incorrect" and result["reason"] == "multiple_solutions"
