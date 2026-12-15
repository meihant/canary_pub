"""Read final GPQA, MMLU-Pro and BBH fields without consulting reference answers."""

import re

POLICY = "bbh-explicit-fields-v3"
FIELD = re.compile(r"(?i)\b(?:final\s+)?answer\s*(?:is\b\s*[:：]?|[:：])\s*\.?\s*")
WRAP = re.compile(r"\\(?:textbf|mathbf|mathrm|text|mathsf|operatorname)\s*\{([^{}]*)\}")
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{([^{}]*)\}")
CHOICE = re.compile(r"(?i)^(?:option\s+|choice\s+)?(?:\(\s*([A-Z])\s*\)|([A-Z])\b)")
AMBIGUOUS = re.compile(
    r"(?i)^\s*\.?(?:\s*[,;/&+|]|\s*\bor\b|\s*\band\b)\s*(?:(?:and|or|option)\s+)*\(?[a-z]\b"
)


def clean(text, dyck=False):
    text = text.replace("**", "").replace("__", "").replace("`", "").replace("$", "")
    text = re.sub(r"\\[()\[\]]", "", text)
    text = text.replace(r"\}", "❵").replace(r"\{", "❴")
    for _ in range(0 if dyck else 3):
        text = WRAP.sub(r"\1", text)
    return text.strip()


def field(final, dyck=False):
    text = clean(final, dyck)
    # Keep the last decision. Do not extract an earlier answer when the last
    # field is empty or ambiguous. Preserve adjacent boxes for ambiguity tests.
    marks = list(FIELD.finditer(text))
    tail = text[marks[-1].end() :].strip() if marks else text
    if dyck:
        # Raw closing braces in this task are data, even when they occur inside a box.
        for _ in range(2):
            match = re.fullmatch(
                r"\\(?:boxed|text|fbox)\s*\{(.*)\}", tail.strip(), re.S
            )
            if not match:
                break
            tail = match[1]
        return tail.replace("❵", "}").replace("❴", "{").strip().rstrip(".")
    boxes = list(BOX.finditer(tail))
    if boxes:
        box = boxes[-1]
        before = tail[: box.start()].rstrip()
        if before:
            if not re.search(
                r"(?i)(?:\bor|\band|[,/])$", before
            ) and not before.endswith("}"):
                tail = tail[box.start() :]
        tail = BOX.sub(r"\1", tail)
    elif not marks and "\n" in tail:
        return ""
    return tail.split("\n", 1)[0].strip().rstrip(".!").strip()


def short_answer(final, multiple_choice=False, category=None):
    value = field(final, category == "dyck_languages")
    value = re.sub(r"^[-•]\s+", "", value)
    if not value:
        return None
    if multiple_choice or category == "choice":
        # Some generations repeat the prompt's literal placeholder "X".
        if multiple_choice:
            value = re.sub(r"^X\s*(?=\(\s*[A-J]\s*\))", "", value, flags=re.I)
        match = CHOICE.match(value)
        if not match:
            # A few BBH examples have a text target even in choice categories.
            return None if multiple_choice else value
        letter = (match[1] or match[2]).upper()
        rest = value[match.end() :]
        if (multiple_choice and letter > "J") or AMBIGUOUS.match(rest):
            return None
        if re.match(r"^\s*\([A-Za-z]\)", rest):
            return None
        if rest and match[2] and not re.match(r"^\s*[.):,–—-]", rest):
            return None
        return letter
    if category == "dyck_languages":
        value = "".join(value.split())
        return " ".join(value) if re.fullmatch(r"[][(){}<>]+", value) else None
    if category in {"multistep_arithmetic_two", "object_counting"}:
        return value if re.fullmatch(r"-?\d+", value) else None
    if category == "word_sorting":
        return " ".join(value.replace(",", " ").split())
    if category in {
        "boolean_expressions",
        "formal_fallacies",
        "causal_judgement",
        "navigate",
        "sports_understanding",
        "web_of_lies",
    }:
        return (
            value
            if value.lower() in {"true", "false", "yes", "no", "valid", "invalid"}
            else None
        )
    return value


def bbh_category(row):
    group = row.get("category")
    if group and group not in {
        "dyck_languages",
        "multistep_arithmetic_two",
        "object_counting",
        "word_sorting",
        "boolean_expressions",
        "formal_fallacies",
        "causal_judgement",
        "navigate",
        "sports_understanding",
        "web_of_lies",
    }:
        return "choice"
    return group


def bbh_answer(final, category):
    """Accept explicit fields with explanatory suffixes, never infer a choice."""
    value = short_answer(final, category=category)
    if value is not None:
        return value
    text = field(final, category == "dyck_languages")
    if category == "choice":
        # The option letter can be followed by a parenthesized description.
        match = re.fullmatch(r"([A-Z])\s+\(([^()]{2,})\)", text)
        if match and not re.search(
            r"(?i)(?:^|\b(?:or|and)\s+)[A-Z]\b(?:$|\s+(?:or|and)\b|[,/])", match[2]
        ):
            if not re.match(r"(?i)^(?:or|and)\b", match[2]):
                return match[1]
    if category in {
        "boolean_expressions",
        "formal_fallacies",
        "causal_judgement",
        "navigate",
        "sports_understanding",
        "web_of_lies",
    }:
        # Never accept "Yes, no", "Yes, or no", or an empty final field.
        text = re.sub(r"^(?:✅|[-•])\s*", "", text)
        terms = r"(?:yes|no|true|false|valid|invalid)"
        match = re.match(rf"(?i)^({terms})(?:$|[,;:]\s+)", text)
        if match and not re.search(rf"(?i)\b{terms}\b", text[match.end() :]):
            return match[1]
    if category == "dyck_languages":
        # Keep the literal braces of a Dyck answer, including escaped braces.
        text = clean(final, dyck=True)
        marks = list(FIELD.finditer(text))
        tail = text[marks[-1].end() :] if marks else text
        match = re.search(
            r"(?m)^[ \t]*(\\(?:boxed|fbox)\{[][❵❴(){}<> \t]*\})[ \t]*[.!]?\s*$", tail
        )
        if match:
            return short_answer(match[1], category=category)
    return None
