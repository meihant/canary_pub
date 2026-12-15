"""Score a single model completion with the original Canary task policies."""

import json
from pathlib import Path
import random
import re
import sys

from .short import bbh_answer, bbh_category, short_answer, POLICY as SHORT_POLICY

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
    from .short import AMBIGUOUS, FIELD, clean

    # A box can contain the label itself and arbitrary nested option math.
    # Extract only a leading choice, keeping any competing alternatives visible.
    text = clean(final)
    boxes = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if boxes:
        before = text[: boxes[-1].start()].rstrip()
        body = text[boxes[-1].end() :]
        fields = list(FIELD.finditer(body))
        if not fields or fields[-1].start() == len(body) - len(body.lstrip()):
            leading = FIELD.sub("", body, count=1) if fields else body
            match = re.match(r"(?i)^\s*(?:option\s+)?\(?([A-J])(?=\b)", leading)
            if match and match[1].upper() in choices:
                rest = leading[match.end() :].lstrip(" )}\t")
                if (
                    AMBIGUOUS.match(rest)
                    or re.search(r"(?i)(?:\bor|\band|[,/])\s*$", before)
                    and re.search(r"(?i)\b[A-J]\b", before[-24:])
                ):
                    return None
                if (
                    not rest
                    or re.match(r"^[.,:)]", rest)
                    or rest.startswith(("\\", "~"))
                    or leading[match.end() :].startswith((")", "}"))
                ):
                    if re.match(
                        r"(?i)^(?:\s*(?:or\b|and\b|[,/])\s*)\\(?:boxed|fbox)", rest
                    ):
                        return None
                    return match[1].upper()
    answer = short_answer(final, True)
    if not answer and choices == "ABCDEFGHIJ":
        # An explicit option followed by its description is still one choice.
        # Do not infer a letter from the description or a placeholder alone.
        from .short import field

        match = re.fullmatch(r"(?i)([A-J])\s+\(([^()]+)\)", field(final))
        if match and not re.match(
            r"(?i)^(?:[a-j]$|(?:or|and)\b|[a-j]\s*(?:,|/|\bor\b|\band\b))",
            match[2].strip(),
        ):
            answer = match[1].upper()
    return answer if answer and answer in choices else None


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
            policy="gpqa-explicit-box-v3",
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
        if task == "mmlu_pro":
            prediction = extract_answer(final, "ABCDEFGHIJ")
        else:
            prediction = bbh_answer(final, bbh_category(row))
        correct = prediction is not None and (
            normalize_short(prediction) == normalize_short(row["verifier"]["answer"])
        )
        return dict(
            status="correct" if correct else "incorrect",
            prediction=prediction,
            policy="mmlu-pro-explicit-box-v3" if task == "mmlu_pro" else SHORT_POLICY,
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
