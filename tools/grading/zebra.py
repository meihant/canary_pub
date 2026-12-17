"""Read the explicit ZebraLogic solution from the final response only."""
import json
import re

POLICY = "zebralogic-explicit-grid-v2"
_FIELD = re.compile(r'(?:^|[{,\n])[ \t\r]*"solution"\s*:\s*')


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate grid key")
    return obj


def parse(final):
    """Require one complete JSON object as the value of the solution field.

    Explanatory text can contain invalid JSON. Do not fill missing grid cells
    or select a grid by its agreement with the reference.
    """
    fields = list(_FIELD.finditer(final))
    if not fields:
        return None, "missing_solution"
    if len(fields) != 1:
        return None, "multiple_solutions"
    try:
        obj, _ = json.JSONDecoder(object_pairs_hook=_unique).raw_decode(
            final, fields[0].end()
        )
    except (ValueError, RecursionError):
        return None, "invalid_solution"
    if not isinstance(obj, dict) or not obj:
        return None, "invalid_solution"
    return obj, None


def grade(final, solution, finish_reason):
    pred, reason = parse(final)
    rows = solution["rows"]
    columns = solution["header"][1:]
    total = len(rows) * len(columns)
    if not total:
        raise ValueError("Empty reference grid")
    correct = 0
    for i, row in enumerate(rows, 1):
        house = pred.get(f"House {i}") if pred else None
        if not isinstance(house, dict):
            continue
        for j, key in enumerate(columns, 1):
            value = house.get(key)
            if isinstance(value, list):
                value = value[0] if len(value) == 1 else None
            if isinstance(value, str) and value.lower().strip() == row[j].lower().strip():
                correct += 1
    return dict(
        status="correct" if correct == total else "incorrect",
        correct_cells=correct,
        total_cells=total,
        final_present=bool(final),
        parsed=pred is not None,
        finish_reason=finish_reason,
        reason=reason,
        policy=POLICY,
    )
