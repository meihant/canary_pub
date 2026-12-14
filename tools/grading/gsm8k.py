"""Canary's completed and length-truncated numeric answer policies."""

from fractions import Fraction
import re

STRICT_POLICY = "gsm8k-strict-completed-final-exact-number-v3"
POLICY = "gsm8k-flexible-final-truncated-last-number-v4"
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"


def scalar(text):
    """Parse a single numeric answer, without partial matches or float rounding."""
    text = text.strip().replace("−", "-").replace(r"\$", "$")
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    if text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2].strip()
    if text.startswith(r"\[") and text.endswith(r"\]"):
        text = text[2:-2].strip()
    if text.startswith("$") and text.endswith("$"):
        text = text.strip("$").strip()
    elif text.startswith("$"):
        text = text[1:].strip()
    if re.fullmatch(NUMBER, text):
        return str(Fraction(text.replace(",", "")))
    match = re.fullmatch(r"(" + NUMBER + r")\s*/\s*(" + NUMBER + r")", text)
    if not match:
        match = re.fullmatch(
            r"\\(?:dfrac|tfrac|frac)\s*\{\s*("
            + NUMBER
            + r")\s*\}\s*\{\s*("
            + NUMBER
            + r")\s*\}",
            text,
        )
    if match:
        a, b = (Fraction(s.replace(",", "")) for s in match.groups())
        return str(a / b) if b else None
    return None


def boxed_answers(text):
    values = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        end = start
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        values.append(text[start : end - 1] if depth == 0 else None)
    return values


def marked_scalar(text):
    text = text.strip().strip("*").strip()
    # Some Qwen answers render the prompt's <answer> placeholder literally.
    # Only unwrap an entire, balanced tag containing a single numeric scalar.
    if text.startswith("<answer>") and text.endswith("</answer>"):
        return scalar(text[len("<answer>") : -len("</answer>")])
    # Accept a box nested in a ####/Final answer line, but never extra prose.
    boxes = boxed_answers(text)
    if text.startswith(r"\boxed") and len(boxes) == 1 and text.endswith("}"):
        match = re.fullmatch(r"\\boxed\s*\{(.*)\}", text, re.S)
        return (
            scalar(boxes[0])
            if boxes[0] is not None and match.group(1) == boxes[0]
            else None
        )
    return scalar(text)


def gold_answer(reference):
    if reference.count("####") != 1:
        raise ValueError("GSM8K reference must have exactly one #### answer")
    result = scalar(reference.split("####", 1)[1])
    if result is None:
        raise ValueError("Invalid GSM8K scalar gold")
    return result


def strict_grade(text, reference, finish_reason):
    gold = gold_answer(reference)
    result = {
        "status": "unknown",
        "prediction": None,
        "gold": gold,
        "policy": STRICT_POLICY,
    }
    if finish_reason != "stop":
        return dict(result, reason="not_complete", finish_reason=finish_reason)
    if text.count("</think>") != 1:
        return dict(result, reason="missing_or_ambiguous_thinking_end")
    final = text.split("</think>", 1)[1]
    final = re.sub(r"<\|[^>]+\|>", "", final).strip()
    if not final or "<think>" in final:
        return dict(result, reason="missing_or_malformed_final")
    candidates = {}
    boxes = boxed_answers(final)
    if boxes:
        candidates["boxed"] = scalar(boxes[-1]) if boxes[-1] is not None else None
    # #### is also a Markdown heading. Ignore prose-only headings if there is
    # an explicit box; numeric-looking but malformed answers remain unknown.
    hashes = re.findall(r"####[ \t]*([^\n]*)", final)
    if boxes:
        hashes = [h for h in hashes if re.match(r"[ \t*]*(?:[+\-$\d.]|<answer>|\\)", h)]
    if hashes:
        candidates["hash_marker"] = marked_scalar(hashes[-1])
    labels = re.findall(
        r"^[ \t]*(?:\*\*)?(?:final (?:numeric(?:al)? )?answer|answer is)"
        r"(?:\*\*)?[ \t]*(?::|=|\bis\b)?[ \t]*(.+)$",
        final,
        re.M | re.I,
    )
    if labels:
        labelled_value = marked_scalar(labels[-1])
        # Prose such as "Final answer: The total is $\\boxed{104}$." must not
        # invalidate a parsed box. Numeric labels still detect contradictions.
        if labelled_value is not None or not candidates:
            candidates["explicit_final"] = labelled_value
    if not candidates:
        return dict(result, reason="no_explicit_final_answer")
    if any(v is None for v in candidates.values()):
        return dict(result, reason="unparseable_explicit_final", extraction=candidates)
    if len(set(candidates.values())) != 1:
        return dict(result, reason="conflicting_final_markers", extraction=candidates)
    prediction = next(iter(candidates.values()))
    return dict(
        result,
        prediction=prediction,
        status="correct" if prediction == gold else "incorrect",
        reason="exact_numeric_match" if prediction == gold else "numeric_mismatch",
        extraction=list(candidates),
    )


def numeric_values(text):
    """Numeric spans, preserving fractions as one value for completed answers."""
    text = text.replace("−", "-")
    pattern = (
        r"\\(?:dfrac|tfrac|frac)\s*\{\s*"
        + NUMBER
        + r"\s*\}\s*\{\s*"
        + NUMBER
        + r"\s*\}|"
        + NUMBER
        + r"\s*/\s*"
        + NUMBER
        + r"|"
        + NUMBER
    )
    return [scalar(m.group()) for m in re.finditer(pattern, text)]


def flexible_scalar(text):
    value = marked_scalar(text)
    if value is not None:
        return value
    # Units and prose are allowed; multiple numeric values remain ambiguous.
    values = numeric_values(text)
    return values[0] if len(values) == 1 else None


def grade(text, reference, finish_reason):
    gold = gold_answer(reference)
    result = dict(
        status="unknown",
        prediction=None,
        gold=gold,
        policy=POLICY,
        finish_reason=finish_reason,
    )
    text = re.sub(r"<\|[^>]+\|>", "", text).replace("−", "-")
    if finish_reason == "length":
        numbers = re.findall(NUMBER, text)
        prediction = scalar(numbers[-1]) if numbers else None
        extraction = "truncated_last_number"
    elif finish_reason == "stop":
        strict = strict_grade(text, reference, finish_reason)
        if strict["status"] != "unknown":
            return dict(strict, policy=POLICY, finish_reason=finish_reason)
        if text.count("</think>") != 1:
            return dict(result, reason="missing_or_ambiguous_thinking_end")
        final = text.split("</think>", 1)[1].strip()
        candidates = {}
        boxes = boxed_answers(final)
        if boxes:
            candidates["boxed"] = (
                flexible_scalar(boxes[-1]) if boxes[-1] is not None else None
            )
        hashes = re.findall(r"####[ \t]*([^\n]*)", final)
        hashes = [h for h in hashes if re.search(r"\d", h)]
        if hashes:
            candidates["hash_marker"] = flexible_scalar(hashes[-1])
        labels = re.findall(
            r"^[ \t]*(?:\*\*)?(?:final (?:numeric(?:al)? )?answer|answer is)"
            r"(?:\*\*)?[ \t]*(?::|=|\bis\b)?[ \t]*([^\n]+)",
            final,
            re.M | re.I,
        )
        labels = [line for line in labels if re.search(r"\d", line)]
        if labels:
            candidates["explicit_final"] = flexible_scalar(labels[-1])
        if candidates:
            if any(v is None for v in candidates.values()):
                return dict(
                    result, reason="ambiguous_final_answer", extraction=candidates
                )
            if len(set(candidates.values())) != 1:
                return dict(
                    result, reason="conflicting_final_markers", extraction=candidates
                )
            prediction = next(iter(candidates.values()))
            extraction = list(candidates)
        else:
            lines = [
                line.strip() for line in final.split("\n") if re.search(r"\d", line)
            ]
            prediction = flexible_scalar(lines[-1]) if lines else None
            extraction = "final_numeric_line"
    else:
        return dict(result, reason="unsupported_finish_reason")
    if prediction is None:
        return dict(
            result, reason="no_unambiguous_numeric_answer", extraction=extraction
        )
    return dict(
        result,
        prediction=prediction,
        status="correct" if prediction == gold else "incorrect",
        reason="exact_numeric_match" if prediction == gold else "numeric_mismatch",
        extraction=extraction,
    )
