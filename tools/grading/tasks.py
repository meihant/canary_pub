"""Score a single model completion with the original Canary task policies."""

from pathlib import Path
import random
import re
import sys

from . import mmlu, zebra
from .short import bbh_answer, bbh_category, POLICY as SHORT_POLICY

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


def extract_answer(final, choices="ABCD"):
    """Read a single explicit option letter from the final response."""
    # Use the same field and conflict checks as MMLU-Pro. A GPQA answer
    # must be a single A-D label, independent of the reference choice.
    letter = mmlu.parse(final)
    return letter if letter and letter in choices else None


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
            policy="gpqa-explicit-choice-v4",
            finish_reason=finish_reason,
            final_present=bool(final),
            reason=None if answer else "missing_or_ambiguous_final_answer",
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

        result = grade_code(row, final, study, env)
        if task == "livecodebench":
            result.update(
                policy="lcb-last-block-v2",
                finish_reason=finish_reason,
                final_present=bool(final),
            )
        return result
    if task in ("mmlu_pro", "bbh"):
        details = {}
        if task == "mmlu_pro":
            prediction = mmlu.parse(final)
            if prediction and prediction not in mmlu.options(
                row.get("problem", ""), row.get("question", "")
            ):
                details["invalid_option"] = prediction
                prediction = None
        else:
            prediction = bbh_answer(final, bbh_category(row))
        correct = prediction is not None and (
            normalize_short(prediction) == normalize_short(row["verifier"]["answer"])
        )
        return dict(
            status="correct" if correct else "incorrect",
            prediction=prediction,
            policy=mmlu.POLICY if task == "mmlu_pro" else SHORT_POLICY,
            **details,
            finish_reason=finish_reason,
            final_present=bool(final),
            reason=None if prediction else "missing_or_ambiguous_final_answer",
        )
    if task == "zebralogic":
        solution_gold = row["verifier"].get("solution")
        if not solution_gold:
            raise ValueError(
                "ZebraLogic requires authorized gold in the frozen input verifier"
            )
        if any(value == "___" for values in solution_gold["rows"] for value in values):
            raise ValueError("ZebraLogic public placeholders are not gold answers")

        return zebra.grade(final, solution_gold, finish_reason)
    raise ValueError(task)
