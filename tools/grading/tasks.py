"""Score a single model completion with the original Canary task policies."""

import json
from pathlib import Path
import random
import re
import sys

POLICY = "cross-task-final-section-mathverify-humaneval-ifeval-v1"


def final_section(text):
    # All prompts open Qwen thinking. No closing tag means no final response.
    return text.rsplit("</think>", 1)[1].strip() if "</think>" in text else ""


def last_box(text):
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return None


def extract_answer(final):
    """Read explicit final choices, including Markdown and LaTeX formatting.

    Callers pass only text after </think>. No inference from the gold answer,
    option descriptions, or an arbitrary last letter. Latest explicit choice wins.
    """
    text = re.sub(r"\\(?:textbf|mathbf|text|mathrm)\s*\{([^{}]*)\}", r"\1", final)
    # Also allow an option description or a missing closing brace after an
    # otherwise explicit boxed choice (a common malformed-LaTeX response).
    text = re.sub(
        r"\\(?:boxed|fbox)\s*\{\s*\(?([A-D])\)?(?=\s|[}).,]|$)",
        r" Answer: \1 ",
        text,
        flags=re.I,
    )
    text = text.replace("**", "").replace("`", "").replace("$", "")
    matches = list(
        re.finditer(r"(?i)\b(?:final\s+)?answer\s*(?::|is\b)\s*\(?([A-D])\)?\b", text)
    )
    if matches:
        match = matches[-1]
        # A list of possible choices is not a final decision.
        if re.match(
            r"\s*(?:,|/|\bor\b|\band\b)\s*[A-D]\b", text[match.end() :], flags=re.I
        ):
            return None
        return match.group(1).upper()
    match = re.fullmatch(r"\s*\(?([A-D])\)?[.!]?\s*", text, flags=re.I)
    return match.group(1).upper() if match else None


def zebra_grade(text, solution, parse):
    final = final_section(text)
    obj = parse(final)
    pred = obj.get("solution") if isinstance(obj, dict) else None
    correct = 0
    total = len(solution["rows"]) * (len(solution["header"]) - 1)
    assert total > 0
    for i, row in enumerate(solution["rows"]):
        for j, key in enumerate(solution["header"][1:], 1):
            value = (
                pred.get(f"House {i + 1}", {}).get(key)
                if isinstance(pred, dict)
                and isinstance(pred.get(f"House {i + 1}", {}), dict)
                else None
            )
            if isinstance(value, list):
                value = value[0] if value else None
            if (
                isinstance(value, str)
                and value.lower().strip() == row[j].lower().strip()
            ):
                correct += 1
    return dict(
        status="correct" if correct == total else "incorrect",
        correct_cells=correct,
        total_cells=total,
        final_present=bool(final),
        parsed=isinstance(pred, dict),
        policy="official_grid_comparison_final_section_v1",
    )


def short_answer(final, multiple_choice=False):
    boxed = last_box(final)
    if multiple_choice:
        pattern = r"(?i)\b(?:final\s+)?answer\s*(?::|is\b)\s*\(?([A-J])\)?\b"
        found = list(re.finditer(pattern, final.replace("**", "").replace("$", "")))
        if found:
            return found[-1].group(1).upper()
        if boxed and re.fullmatch(r"\(?[A-J]\)?", boxed.strip(), re.I):
            return boxed.strip("() ").upper()
        single = re.fullmatch(r"\s*\(?([A-J])\)?[.!]?\s*", final, re.I)
        return single.group(1).upper() if single else None
    found = list(
        re.finditer(
            r"(?im)(?:^|\b)(?:final\s+)?answer\s*(?::|is\b)\s*([^\n]+)",
            final.replace("**", ""),
        )
    )
    return (
        found[-1].group(1).strip()
        if found
        else boxed or (final.strip() if "\n" not in final.strip() else None)
    )


def normalize_short(value):
    if value is None:
        return None
    value = value.strip().rstrip(".").strip().strip("$").strip()
    if re.fullmatch(r"\([A-Za-z]\)", value):
        value = value[1:-1]
    return " ".join(value.casefold().split())


def grade(row, text, finish_reason, study, env):
    final = final_section(text)
    base = dict(policy=POLICY, finish_reason=finish_reason, final_present=bool(final))
    if row["task"] == "gsm8k":
        from .gsm8k import grade as gsm8k_grade

        return gsm8k_grade(text, row["verifier"]["answer"], finish_reason)
    if row["task"] == "aime2026":
        from math_verify import LatexExtractionConfig, parse

        answer = last_box(final)
        base.update(
            policy="aime-completed-final-box-exact-integer-v1", prediction=answer
        )
        if finish_reason != "stop" or answer is None:
            return dict(
                base, status="incorrect", reason="unfinished_or_missing_final_box"
            )
        parsed = parse(
            "$" + answer + "$",
            extraction_config=[LatexExtractionConfig()],
            extraction_mode="first_match",
            fallback_mode="first_match",
            parsing_timeout=5,
        )
        values = [v for v in parsed if not isinstance(v, str)]
        correct = bool(
            len(values) == 1
            and getattr(values[0], "is_number", False)
            and (values[0] - int(row["verifier"]["answer"])).is_zero is True
        )
        return dict(base, status="correct" if correct else "incorrect")
    if row["task"] == "gpqa":
        answer = extract_answer(final)
        return dict(
            base,
            status="correct" if answer == row["verifier"]["answer"] else "incorrect",
            prediction=answer,
            reason=None if answer else "missing_final_answer_marker",
        )
    if row["task"] == "math500":
        from math_verify import LatexExtractionConfig, parse, verify

        answer = last_box(final)
        if answer is None:
            return dict(
                base, status="incorrect", reason="missing_final_box", prediction=None
            )
        gold = parse(
            "$" + row["verifier"]["answer"] + "$",
            extraction_config=[LatexExtractionConfig()],
            parsing_timeout=5,
        )
        if not gold:
            raise ValueError("Unparseable MATH gold")
        pred = parse(
            "$" + answer + "$",
            extraction_config=[LatexExtractionConfig()],
            parsing_timeout=5,
        )
        correct = bool(pred and verify(gold, pred, timeout_seconds=5))
        return dict(
            base, status="correct" if correct else "incorrect", prediction=answer
        )
    if row["task"] == "ifeval":
        vendor = str(Path(__file__).resolve().parent / "third_party/ifeval")
        if vendor not in sys.path:
            sys.path.insert(0, vendor)
        from instruction_following_eval import evaluation_lib
        import langdetect

        langdetect.DetectorFactory.seed = 0
        random.seed(42)
        inp = evaluation_lib.InputExample(**row["verifier"])
        strict = evaluation_lib.test_instruction_following_strict(
            inp, {inp.prompt: final}
        )
        random.seed(42)
        loose = evaluation_lib.test_instruction_following_loose(
            inp, {inp.prompt: final}
        )
        return dict(
            base,
            status="correct" if strict.follow_all_instructions else "incorrect",
            strict_prompt=bool(strict.follow_all_instructions),
            loose_prompt=bool(loose.follow_all_instructions),
            strict_instructions=[bool(v) for v in strict.follow_instruction_list],
            loose_instructions=[bool(v) for v in loose.follow_instruction_list],
        )
    task = row["task"]
    if task in ("humanevalplus", "livecodebench"):
        from .code import grade as grade_code

        return grade_code(row, final, study, env)
    if task == "mmlu_pro":
        prediction = short_answer(final, True)
        return dict(
            status="correct"
            if prediction == row["verifier"]["answer"]
            else "incorrect",
            prediction=prediction,
        )
    if task == "bbh":
        prediction = short_answer(final)
        return dict(
            status="correct"
            if normalize_short(prediction) == normalize_short(row["verifier"]["answer"])
            else "incorrect",
            prediction=prediction,
        )
    if task == "zebralogic":
        solution_gold = row["verifier"].get("solution")
        if not solution_gold:
            raise ValueError(
                "ZebraLogic requires authorized gold in the frozen input verifier"
            )
        if any(value == "___" for values in solution_gold["rows"] for value in values):
            raise ValueError("ZebraLogic public placeholders are not gold answers")

        def parse(text):
            decoder = json.JSONDecoder()
            result = None
            for index, char in enumerate(text):
                if char == "{":
                    try:
                        value, _ = decoder.raw_decode(text[index:])
                        if isinstance(value, dict) and "solution" in value:
                            result = value
                    except ValueError:
                        pass
            return result

        return zebra_grade(text, solution_gold, parse)
    raise ValueError(task)
